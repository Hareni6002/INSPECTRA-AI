"""Reconcile finalized per-image CPU evaluation records into report and CSV."""
import csv, json, shutil
from collections import Counter, defaultdict
from pathlib import Path

root = Path('backend/reports/grounding_sam_cpu_five_class_evaluation')
individual = root / 'individual'
preview_root = root / 'previews'
preview_root.mkdir(exist_ok=True)
expected_report = json.loads((root / 'results.json').read_text(encoding='utf-8'))
expected = expected_report.get('images', [])
records = []
all_records = []
for path in individual.glob('*.json'):
    try:
        all_records.append(json.loads(path.read_text(encoding='utf-8')))
    except Exception:
        pass
by_image = {str(Path(r.get('image', '')).resolve()): r for r in all_records if r.get('image')}
for item in expected:
    key = str(Path(item['image']).resolve())
    rec = by_image.get(key, item)
    records.append(rec)
    src = Path(rec.get('image', '')).name
    candidates = list(individual.glob(f"{rec.get('source_class','').lower()}__{Path(src).stem}.*"))
    for candidate in candidates:
        if candidate.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
            shutil.copy2(candidate, preview_root / candidate.name)
            break

classes = ['Corrosion', 'Crack', 'Dampness', 'Spalling', 'Vegetation']
class_wise = {}
csv_rows = []
for source in classes:
    src_records = [r for r in records if r.get('source_class') == source]
    detections = [d for r in src_records for d in (r.get('detections') or [])]
    pred_counts = Counter(d.get('class_name', 'Unknown') for d in detections)
    cross = [d for d in detections if d.get('class_name') != source]
    missing = [r.get('image') for r in src_records if not any(d.get('class_name') == source for d in (r.get('detections') or []))]
    conf = [float(d.get('confidence', 0.0)) for d in detections]
    class_wise[source] = {
        'images': len(src_records),
        'detections': len(detections),
        'predicted_class_counts': dict(pred_counts),
        'cross_class_detections': len(cross),
        'missing_on_source_class_images': len(missing),
        'missing_images': missing,
        'confidence_percent': conf,
        'confidence_min': min(conf) if conf else None,
        'confidence_max': max(conf) if conf else None,
        'confidence_mean': (sum(conf) / len(conf)) if conf else None,
        'source_class_agreement_diagnostic': sum(d.get('class_name') == source for d in detections),
        'source_class_agreement_is_not_precision': True,
    }
    for r in src_records:
        for d in (r.get('detections') or []):
            b = d.get('box_xyxy') or [None] * 4
            csv_rows.append({
                'image': Path(r.get('image', '')).name,
                'source_class': source,
                'predicted_class': d.get('class_name'),
                'confidence_percent': d.get('confidence'),
                'box_x1': b[0], 'box_y1': b[1], 'box_x2': b[2], 'box_y2': b[3],
                'box_width_pixels': d.get('box_width_pixels'),
                'box_height_pixels': d.get('box_height_pixels'),
                'verification_status': d.get('verification_status', 'UNVERIFIED'),
                'cross_class_diagnostic': d.get('class_name') != source,
            })

final = {
    'status': 'COMPLETED',
    'mode': 'detection_only',
    'device': 'cpu',
    'max_image_side': 512,
    'images_requested': 15,
    'images_processed': len(records),
    'images': records,
    'class_wise': class_wise,
    'limitations': [
        'Source folder names are diagnostic categories only; they are not bounding-box ground truth.',
        'All candidate detections remain UNVERIFIED.',
        'This is a zero-shot pilot and does not establish model precision or recall.',
        'Detection-only CPU timings are not real-time performance.',
    ],
}
(root / 'final_results.json').write_text(json.dumps(final, indent=2), encoding='utf-8')
with (root / 'class_wise_evaluation.csv').open('w', newline='', encoding='utf-8') as f:
    fields = ['image','source_class','predicted_class','confidence_percent','box_x1','box_y1','box_x2','box_y2','box_width_pixels','box_height_pixels','verification_status','cross_class_diagnostic']
    writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(csv_rows)
print(json.dumps({'images': len(records), 'detections': len(csv_rows), 'class_wise': class_wise}, indent=2))
