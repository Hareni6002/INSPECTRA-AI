"""Create a read-only-source CVAT upload package for manual annotation.

The package contains copied images and metadata only. No labels or boxes are
created, and the source dataset is never written to.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import cv2


CLASS_MAPPING = [
    {"id": 0, "name": "Corrosion", "folder": "corrosion"},
    {"id": 1, "name": "Crack", "folder": "crack"},
    {"id": 2, "name": "Dampness", "folder": "dampness"},
    {"id": 3, "name": "Spalling", "folder": "spalling"},
    {"id": 4, "name": "Vegetation", "folder": "vegetation"},
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main() -> None:
    source_root = Path("backend/datasets/annotations").resolve()
    package_root = Path("backend/datasets/cvat_upload_package").resolve()
    images_root = package_root / "images"
    images_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for class_info in CLASS_MAPPING:
        source_dir = source_root / f"annotation {class_info['folder']}"
        destination_dir = images_root / class_info["folder"]
        destination_dir.mkdir(parents=True, exist_ok=True)
        source_files = sorted(
            (p for p in source_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda p: p.name.lower(),
        )
        for source in source_files:
            destination = destination_dir / source.name
            if destination.exists():
                raise FileExistsError(f"Destination collision: {destination}")
            image = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f"OpenCV could not decode source image: {source}")
            height, width = image.shape[:2]
            shutil.copy2(source, destination)
            rows.append(
                {
                    "filename": source.name,
                    "class": class_info["name"],
                    "class_id": class_info["id"],
                    "width": width,
                    "height": height,
                    "source_relative_path": str(source.relative_to(source_root)).replace("\\", "/"),
                    "cvat_upload_path": str(destination.relative_to(package_root)).replace("\\", "/"),
                }
            )

    rows.sort(key=lambda row: (int(row["class_id"]), str(row["filename"]).lower()))
    fields = ["filename", "class", "class_id", "width", "height", "source_relative_path", "cvat_upload_path"]
    with (package_root / "image_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (package_root / "image_manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (package_root / "class_mapping.json").write_text(
        json.dumps(
            {
                "task": "YOLO object detection",
                "classes": [{"id": item["id"], "name": item["name"]} for item in CLASS_MAPPING],
                "coordinate_format": "class_id x_center y_center width height",
                "coordinate_system": "normalized to [0, 1]",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (package_root / "README.md").write_text(
        "# INSPECTRA AI CVAT upload package\n\n"
        "This package contains copies of the 1,000 original images from `backend/datasets/annotations/`, grouped under `images/` by their existing provenance class. Original images are not modified.\n\n"
        "The class folder is provenance only. It is not a bounding-box label, and no YOLO TXT files are included. Do not convert the embedded colored rectangles into annotations automatically.\n\n"
        "## Canonical labels\n\n"
        "| ID | Label |\n|---:|---|\n| 0 | Corrosion |\n| 1 | Crack |\n| 2 | Dampness |\n| 3 | Spalling |\n| 4 | Vegetation |\n\n"
        "## CVAT workflow\n\n"
        "1. Create a CVAT Object Detection project/task with these five labels and IDs.\n"
        "2. Upload the images under `images/`. Keep the class folders as provenance; do not use them as automatic box labels.\n"
        "3. Draw tight, axis-aligned boxes around each visible defect instance. Ignore the colored rectangles and their text as pixels; they are burned into the images and are only visual guidance.\n"
        "4. Review every image at high zoom, including thin cracks, overlapping defects, clipped regions, and images with no visible defect.\n"
        "5. Export using CVAT's **YOLO 1.1 / YOLO Detection** format, not YOLO classification, segmentation, or Ultralytics TXT variants with incompatible fields.\n"
        "6. The export should contain one `.txt` file per image using `class_id x_center y_center width height`, with normalized coordinates in `[0, 1]`.\n"
        "7. Validate the export against the manifest before training. Do not start training until missing, malformed, orphan, and duplicate labels are resolved.\n\n"
        "## Manifest\n\n"
        "`image_manifest.csv` and `image_manifest.json` contain filename, provenance class, canonical class ID, width, height, source path, and package path.\n",
        encoding="utf-8",
    )
    print(json.dumps({"images": len(rows), "package": str(package_root)}, indent=2))
    for item in CLASS_MAPPING:
        count = sum(row["class_id"] == item["id"] for row in rows)
        print(f"{item['name']}: {count}")


if __name__ == "__main__":
    main()
