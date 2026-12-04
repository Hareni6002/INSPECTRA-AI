"""Prepare a label-free CVAT upload package from the 50-image review workspace."""
import csv, json, shutil
from pathlib import Path
from PIL import Image

root = Path('backend/datasets/annotation_review_workspace')
source = root / 'images'
out = root / 'cvat_export'
if out.exists():
    raise SystemExit(f'Refusing to overwrite existing export: {out}')
(out / 'images').mkdir(parents=True)
classes = {'0': 'Corrosion', '1': 'Crack', '2': 'Dampness', '3': 'Spalling', '4': 'Vegetation'}
rows = []
for image in sorted(source.rglob('*')):
    if image.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
        continue
    rel = image.relative_to(source)
    target = out / 'images' / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image, target)
    with Image.open(image) as im:
        source_class = rel.parts[0] if len(rel.parts) > 1 else ''
        rows.append({
            'filename': image.name,
            'source_class': source_class.capitalize(),
            'source_class_is_provenance_only': True,
            'width': im.width,
            'height': im.height,
            'relative_path': str(rel).replace('\\', '/'),
        })
(out / 'class_mapping.json').write_text(json.dumps(classes, indent=2), encoding='utf-8')
(out / 'image_manifest.json').write_text(json.dumps({'image_count': len(rows), 'classes': classes, 'images': rows}, indent=2), encoding='utf-8')
with (out / 'image_manifest.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
readme = '''# INSPECTRA AI 50-image CVAT annotation export

This is a label-free upload package for the 50-image pilot. Images are copied from `annotation_review_workspace/images/`; originals are unchanged. Source folders are provenance only and must not be converted into boxes or labels.

Create a CVAT Object Detection task with these labels: 0 Corrosion, 1 Crack, 2 Dampness, 3 Spalling, 4 Vegetation. Draw tight boxes around each actual visible defect and export as YOLO Detection format. Do not import the unverified candidate TXT files as ground truth.
'''
(out / 'README.md').write_text(readme, encoding='utf-8')
print(json.dumps({'output': str(out), 'images': len(rows), 'labels': 0}, indent=2))
