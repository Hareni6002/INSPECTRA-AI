"""Prepare a 50-image Grounding DINO + SAM pilot without fabricating labels.

If the Grounding DINO checkpoint is unavailable, this script still creates the
balanced selection and a detailed blocked-run report. Original images are only
read and copied; no source file is changed.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import cv2
import torch


CLASSES = [
    (0, "corrosion", "Corrosion"),
    (1, "crack", "Crack"),
    (2, "dampness", "Dampness"),
    (3, "spalling", "Spalling"),
    (4, "vegetation", "Vegetation"),
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def select_evenly(paths: list[Path], count: int) -> list[Path]:
    paths = sorted(paths, key=lambda p: p.name.lower())
    if len(paths) < count:
        raise ValueError(f"Expected at least {count} images, found {len(paths)}")
    if len(paths) == count:
        return paths
    indices = [round(i * (len(paths) - 1) / (count - 1)) for i in range(count)]
    return [paths[index] for index in indices]


def main() -> None:
    source_root = Path("backend/datasets/building defects").resolve()
    output_root = Path("backend/datasets/annotation_pilot").resolve()
    selected_root = output_root / "selected_images"
    labels_root = output_root / "labels"
    previews_root = output_root / "previews"
    for directory in (selected_root, labels_root, previews_root):
        directory.mkdir(parents=True, exist_ok=True)

    sam_checkpoint = Path("backend/datasets/defects_detection/ai_annotation/pilot/models/sam_vit_b_01ec64.pth").resolve()
    processor_cached = False
    detector_checkpoint = False
    try:
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny", local_files_only=True)
        processor_cached = True
        try:
            AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny", local_files_only=True)
            detector_checkpoint = True
        except Exception:
            detector_checkpoint = False
    except Exception:
        pass

    capability = {
        "transformers_installed": importlib.util.find_spec("transformers") is not None,
        "segment_anything_installed": importlib.util.find_spec("segment_anything") is not None,
        "sam_checkpoint": str(sam_checkpoint),
        "sam_checkpoint_exists": sam_checkpoint.is_file(),
        "grounding_dino_processor_cached": processor_cached,
        "grounding_dino_checkpoint_cached": detector_checkpoint,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }

    report = {
        "status": "BLOCKED_NO_GROUNDING_DINO_CHECKPOINT",
        "dataset": str(source_root),
        "output": str(output_root),
        "selection_method": "10 evenly spaced images after case-insensitive filename sorting per class",
        "requested_images": 50,
        "images_selected": 0,
        "images_processed": 0,
        "candidate_boxes": 0,
        "sam_masks": 0,
        "labels_written": 0,
        "model_availability": capability,
        "grounding_model": "IDEA-Research/grounding-dino-tiny",
        "sam_model": "sam_vit_b",
        "limitations": [
            "Grounding DINO checkpoint is not present in the project or local Transformers cache.",
            "The environment is CPU-only; the existing pilot previously required a GPU for practical execution.",
            "SAM alone cannot identify or class the five defect types without detector prompts.",
            "No candidate boxes, masks, confidence scores, or YOLO labels were fabricated.",
            "The embedded colored rectangles in other dataset images were not used as annotations.",
        ],
        "classes": {},
        "errors": [],
    }

    for class_id, folder_name, class_name in CLASSES:
        source_dir = source_root / folder_name
        files = [p for p in source_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        selected = select_evenly(files, 10)
        class_records = []
        destination_dir = selected_root / folder_name
        destination_dir.mkdir(parents=True, exist_ok=True)
        for source in selected:
            destination = destination_dir / source.name
            image = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
            if image is None:
                report["errors"].append({"image": str(source), "error": "OpenCV could not decode image"})
                continue
            height, width = image.shape[:2]
            shutil.copy2(source, destination)
            class_records.append(
                {
                    "class_id": class_id,
                    "class_name": class_name,
                    "source_image": str(source),
                    "selected_image": str(destination),
                    "filename": source.name,
                    "width": width,
                    "height": height,
                    "detection_status": "not_run_missing_grounding_dino_checkpoint",
                    "candidate_boxes": [],
                    "sam_masks": [],
                }
            )
        report["classes"][class_name] = {
            "class_id": class_id,
            "selected": len(class_records),
            "processed": 0,
            "candidate_boxes": 0,
            "sam_masks": 0,
            "successful": 0,
            "uncertain": 0,
            "failed": len(class_records),
            "images": class_records,
        }
        report["images_selected"] += len(class_records)

    if capability["grounding_dino_checkpoint_cached"] and capability["sam_checkpoint_exists"]:
        report["status"] = "READY_TO_RUN"
        report["limitations"] = ["The pilot selection is prepared; detector execution can proceed when run with the available checkpoints."]
    (output_root / "pilot_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "images_selected": report["images_selected"], "candidate_boxes": report["candidate_boxes"], "labels_written": report["labels_written"]}, indent=2))


if __name__ == "__main__":
    main()
