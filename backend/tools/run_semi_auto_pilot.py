"""Run a 25-image, five-class Grounding DINO + SAM candidate-label pilot.

All predictions are explicitly unverified and are written outside the source
dataset. This script is intentionally bounded to five images per class.
"""
from __future__ import annotations

import csv
import json
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from backend.services.detection_service import CANONICAL_CLASSES, DetectionService


SOURCE = Path('backend/datasets/building defects')
OUTPUT = Path('backend/datasets/semi_auto_annotation_pilot')
CLASSES = ['corrosion', 'crack', 'dampness', 'spalling', 'vegetation']
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
PER_CLASS = 5


def select_evenly(items: list[Path], count: int) -> list[Path]:
    items = sorted(items, key=lambda p: p.name.lower())
    if len(items) < count:
        raise RuntimeError(f'{items[0].parent}: expected {count}, found {len(items)}')
    if len(items) == count:
        return items
    indices = [round(i * (len(items) - 1) / (count - 1)) for i in range(count)]
    return [items[i] for i in indices]


def write_yolo(path: Path, detections: list[dict], width: int, height: int) -> None:
    lines = []
    for d in detections:
        x1, y1, x2, y2 = d['box_xyxy']
        cx = ((x1 + x2) / 2) / width
        cy = ((y1 + y2) / 2) / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        lines.append(f"{int(d['class_id'])} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    if lines:
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def quality(d: dict, width: int, height: int) -> tuple[str, dict]:
    x1, y1, x2, y2 = d['box_xyxy']
    area_ratio = max(0.0, (x2 - x1) * (y2 - y1) / (width * height))
    border_touching = x1 <= 1 or y1 <= 1 or x2 >= width - 1 or y2 >= height - 1
    confidence = float(d.get('confidence', 0.0))
    sam_confidence = float(d.get('sam_confidence', 0.0))
    indicators = {
        'bbox_area_ratio': round(area_ratio, 6),
        'border_touching': bool(border_touching),
        'confidence_percent': confidence,
        'sam_confidence_percent': sam_confidence,
        'coordinates_valid': bool(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height),
        'verification_status': 'UNVERIFIED',
    }
    if not indicators['coordinates_valid']:
        return 'rejected', {**indicators, 'quality_reason': 'invalid_coordinates'}
    if confidence >= 45.0 and area_ratio <= 0.40 and sam_confidence >= 50.0:
        return 'high_confidence', {**indicators, 'quality_reason': 'confidence_and_localization_indicators_passed'}
    reasons = []
    if confidence < 45.0:
        reasons.append('lower_detector_confidence')
    if area_ratio > 0.40:
        reasons.append('large_box_area_flag')
    if sam_confidence < 50.0:
        reasons.append('lower_sam_score')
    if border_touching:
        reasons.append('touches_image_border')
    return 'uncertain', {**indicators, 'quality_reason': reasons or ['manual_review_required']}


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise SystemExit(f'Refusing to overwrite existing pilot output: {OUTPUT}')
    for sub in ['selected_images', 'masks', 'previews/all', 'high_confidence/labels', 'high_confidence/previews', 'uncertain/labels', 'uncertain/previews', 'rejected/previews']:
        (OUTPUT / sub).mkdir(parents=True, exist_ok=True)

    selected = []
    for folder in CLASSES:
        files = [p for p in (SOURCE / folder).rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS]
        for image in select_evenly(files, PER_CLASS):
            target = OUTPUT / 'selected_images' / folder / image.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, target)
            selected.append((folder, target, image))

    manifest_rows = []
    for folder, target, source in selected:
        img = cv2.imread(str(target), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        manifest_rows.append({'image': str(target), 'source_image': str(source), 'source_class': folder.capitalize(), 'width': w, 'height': h})
    with (OUTPUT / 'selection_manifest.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=manifest_rows[0].keys()); writer.writeheader(); writer.writerows(manifest_rows)

    service = DetectionService(
        dino_checkpoint='backend/models/grounding_dino/groundingdino_swint_ogc.pth',
        sam_checkpoint='backend/models/sam/sam_vit_b_01ec64.pth',
        confidence=0.30, text_threshold=0.25, max_area_ratio=0.65,
        max_image_side=512, enable_sam=True,
        mask_output_dir=str(OUTPUT / 'masks'),
    )
    records = []
    bucket_counts = Counter()
    class_stats = defaultdict(lambda: Counter())
    started_all = time.perf_counter()
    for folder, target, source in selected:
        source_class = folder.capitalize()
        preview = OUTPUT / 'previews' / 'all' / f'{folder}__{target.name}'
        started = time.perf_counter()
        try:
            result = service.predict(str(target), str(preview), enable_sam=True)
            image = cv2.imread(str(target), cv2.IMREAD_COLOR)
            height, width = image.shape[:2]
            kept = []
            for d in result.get('detections', []):
                bucket, indicators = quality(d, width, height)
                candidate = dict(d)
                candidate['source_class'] = source_class
                candidate['quality_bucket'] = bucket
                candidate['localization_quality'] = indicators
                kept.append(candidate)
                bucket_counts[bucket] += 1
                class_stats[source_class][f'{bucket}_count'] += 1
                class_stats[source_class][f"predicted_{d.get('class_name')}"] += 1
                if bucket in {'high_confidence', 'uncertain'}:
                    label_dir = OUTPUT / bucket / 'labels' / folder
                    preview_dir = OUTPUT / bucket / 'previews' / folder
                    label_dir.mkdir(parents=True, exist_ok=True); preview_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(preview, preview_dir / preview.name)
            by_bucket = {b: [d for d in kept if d['quality_bucket'] == b] for b in ['high_confidence', 'uncertain', 'rejected']}
            for bucket in ['high_confidence', 'uncertain']:
                if by_bucket[bucket]:
                    write_yolo(OUTPUT / bucket / 'labels' / folder / f'{target.stem}.txt', by_bucket[bucket], width, height)
            if not kept:
                (OUTPUT / 'rejected' / 'previews' / folder).mkdir(parents=True, exist_ok=True)
                shutil.copy2(preview, OUTPUT / 'rejected' / 'previews' / folder / preview.name)
                bucket_counts['rejected_image'] += 1
                class_stats[source_class]['rejected_image_count'] += 1
            record = {'source_class': source_class, 'source_image': str(source), 'selected_image': str(target), 'status': result.get('status'), 'seconds': round(time.perf_counter() - started, 3), 'detections': kept, 'filtered_counts': result.get('filtered_counts', {}), 'timings': result.get('timings', {}), 'preview': str(preview), 'verification_status': 'UNVERIFIED'}
        except Exception as exc:
            bucket_counts['failed_image'] += 1; class_stats[source_class]['failed_image_count'] += 1
            record = {'source_class': source_class, 'source_image': str(source), 'selected_image': str(target), 'status': 'failed', 'seconds': round(time.perf_counter() - started, 3), 'detections': [], 'error': f'{type(exc).__name__}: {exc}', 'verification_status': 'UNVERIFIED'}
        records.append(record)

    for source_class in [x.capitalize() for x in CLASSES]:
        for bucket in ['high_confidence', 'uncertain', 'rejected_image', 'failed_image']:
            class_stats[source_class].setdefault(f'{bucket}_count', 0)
        class_stats[source_class]['images'] = PER_CLASS
        class_stats[source_class]['insufficient_detections'] = class_stats[source_class]['high_confidence_count'] == 0

    report = {
        'status': 'COMPLETED_UNVERIFIED_PILOT', 'images_requested': 25, 'images_processed': len(records),
        'source_dataset': str(SOURCE), 'output': str(OUTPUT), 'device': getattr(service, 'device', 'cpu'),
        'settings': {'box_threshold': 0.30, 'text_threshold': 0.25, 'max_image_side': 512, 'max_area_ratio': 0.65, 'sam_enabled': True, 'selection_per_class': PER_CLASS},
        'classes': {k: dict(v) for k, v in class_stats.items()}, 'bucket_counts': dict(bucket_counts),
        'total_seconds': round(time.perf_counter() - started_all, 3), 'model_info': service.model_info(),
        'records': records,
        'limitations': ['All boxes and masks are UNVERIFIED candidates.', 'Folder class is provenance/diagnostic metadata, not bounding-box ground truth.', 'High-confidence is a review-priority bucket, not automatic approval.', 'No YOLO training labels were promoted to ground truth.'],
    }
    (OUTPUT / 'pilot_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    for bucket in ['high_confidence', 'uncertain', 'rejected']:
        bucket_records = [r for r in records if any(d.get('quality_bucket') == bucket for d in r.get('detections', [])) or (bucket == 'rejected' and not r.get('detections'))]
        (OUTPUT / bucket / 'records.json').write_text(json.dumps(bucket_records, indent=2), encoding='utf-8')
    (OUTPUT / 'raw_predictions.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    print(json.dumps({'status': report['status'], 'images': len(records), 'bucket_counts': dict(bucket_counts), 'total_seconds': report['total_seconds']}, indent=2))


if __name__ == '__main__':
    main()
