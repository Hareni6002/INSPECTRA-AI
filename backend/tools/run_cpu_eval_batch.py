"""Run a small detection-only CPU evaluation batch with one reused service."""
import argparse, json, time
from pathlib import Path
from backend.services.detection_service import DetectionService

parser = argparse.ArgumentParser()
parser.add_argument('--items', nargs='+', required=True, help='source_class=image_path pairs')
parser.add_argument('--output', required=True)
args = parser.parse_args()
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
service = DetectionService(
    dino_checkpoint='backend/models/grounding_dino/groundingdino_swint_ogc.pth',
    sam_checkpoint='backend/models/sam/sam_vit_b_01ec64.pth',
    max_image_side=512,
)
for item in args.items:
    source_class, image_path = item.split('=', 1)
    image = Path(image_path)
    preview = out / f'{source_class.lower()}__{image.name}'
    started = time.perf_counter()
    try:
        result = service.predict(str(image), str(preview), enable_sam=False)
        record = {
            'source_class': source_class.capitalize(), 'image': str(image),
            'status': result.get('status'),
            'seconds': round(time.perf_counter() - started, 3),
            'detections': result.get('detections', []),
            'filtered_counts': result.get('filtered_counts', {}),
            'timings': result.get('timings', {}),
        }
    except Exception as exc:
        record = {
            'source_class': source_class.capitalize(), 'image': str(image),
            'status': 'failed', 'seconds': round(time.perf_counter() - started, 3),
            'detections': [], 'error': str(exc),
        }
    target = out / f'{source_class.lower()}__{image.stem}.json'
    target.write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps({'image': str(image), 'status': record['status'], 'detections': len(record['detections']), 'seconds': record['seconds']}), flush=True)
