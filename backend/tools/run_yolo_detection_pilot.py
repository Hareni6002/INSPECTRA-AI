"""Evaluate a separate pretrained Ultralytics detection checkpoint on five pilot images.

This is intentionally read-only with respect to existing models and datasets. It writes
only to a new report directory and keeps source defect classes separate from COCO labels.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from PIL import Image
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]
PILOT_ROOT = ROOT / "backend" / "datasets" / "semi_auto_annotation_pilot" / "selected_images"
OUT = ROOT / "backend" / "reports" / "yolo_detection_pilot"
MODEL_NAME = "yolo11n.pt"
CLASS_MAPPING = {0: "Corrosion", 1: "Crack", 2: "Dampness", 3: "Spalling", 4: "Vegetation"}


def main() -> None:
    selected = []
    for defect_class in CLASS_MAPPING.values():
        candidates = sorted((PILOT_ROOT / defect_class.lower()).glob("*"), key=lambda p: p.name.lower())
        image = next(p for p in candidates if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        selected.append((defect_class, image))

    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "previews").mkdir()
    model_started = time.perf_counter()
    model = YOLO(MODEL_NAME)
    model_load_seconds = time.perf_counter() - model_started
    records = []
    for source_class, image_path in selected:
        width, height = Image.open(image_path).size
        started = time.perf_counter()
        results = model.predict(source=str(image_path), task="detect", device="cpu", verbose=False, save=False)
        elapsed = time.perf_counter() - started
        result = results[0]
        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                xyxy = [round(float(v), 3) for v in box.xyxy[0].tolist()]
                cls_id = int(box.cls[0])
                detections.append({
                    "coco_class_id": cls_id,
                    "coco_class_name": result.names[cls_id],
                    "confidence": round(float(box.conf[0]), 6),
                    "box_xyxy": xyxy,
                    "box_normalized": [round(xyxy[0] / width, 6), round(xyxy[1] / height, 6),
                                       round(xyxy[2] / width, 6), round(xyxy[3] / height, 6)],
                })
        preview_path = OUT / "previews" / f"{source_class.lower()}__{image_path.name}"
        result.save(filename=str(preview_path))
        records.append({
            "source_class": source_class,
            "image": str(image_path.relative_to(ROOT)),
            "image_size": {"width": width, "height": height},
            "status": "detected" if detections else "no_detections",
            "detections": detections,
            "inference_seconds_wall_clock": round(elapsed, 6),
            "ultralytics_speed_ms": {k: round(float(v), 3) for k, v in (result.speed or {}).items()},
            "preview": str(preview_path.relative_to(ROOT)),
        })
    report = {
        "status": "COMPLETED",
        "model": MODEL_NAME,
        "model_task": getattr(model, "task", None),
        "device": "cpu",
        "model_load_seconds": round(model_load_seconds, 6),
        "images_requested": 5,
        "images_processed": len(records),
        "selection": "first case-insensitive filename per existing semi-auto pilot class folder",
        "defect_class_mapping_preserved": CLASS_MAPPING,
        "label_semantics": "COCO pretrained detection labels are reported natively; they are not remapped to building-defect classes.",
        "limitations": [
            "COCO pretraining does not claim knowledge of Corrosion, Crack, Dampness, Spalling, or Vegetation as building-defect classes.",
            "Localization comparison is qualitative because the existing pilot boxes are UNVERIFIED and there is no ground-truth IoU evaluation.",
        ],
        "images": records,
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(OUT / 'report.json'), "model_load_seconds": report["model_load_seconds"], "images": records}, indent=2))


if __name__ == "__main__":
    main()
