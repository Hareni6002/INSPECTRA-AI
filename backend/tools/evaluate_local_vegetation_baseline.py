"""Evaluate a fully local Ultralytics checkpoint as a vegetation control.

This deliberately does not change INSPECTRA integration. COCO's ``potted plant``
class is reported as native and is not mapped to wall Vegetation.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from ultralytics import YOLO


def images(root: Path) -> list[Path]:
    dirs = [
        root / "backend/datasets/semi_auto_annotation_pilot/selected_images/vegetation",
        root / "backend/datasets/annotation_review_workspace/images/vegetation",
    ]
    paths = []
    seen_names = set()
    for folder in dirs:
        for path in sorted(folder.glob("*")):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"} and path.name not in seen_names:
                paths.append(path)
                seen_names.add(path.name)
    return paths


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    output = root / "backend/reports/vegetation_model_evaluation/local_coco_baseline"
    preview_dir = output / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    model_path = root / "backend/reports/vegetation_model_evaluation/yolo11n_coco.pt"
    model = YOLO(str(model_path))
    native_names = {int(k): str(v) for k, v in dict(model.names).items()}
    target_ids = {k for k, v in native_names.items() if v == "potted plant"}
    rows = []
    for image in images(root):
        start = time.perf_counter()
        result = model.predict(str(image), device="cpu", verbose=False, conf=0.15)[0]
        elapsed = round(time.perf_counter() - start, 4)
        detections = []
        if result.boxes is not None:
            for xyxy, confidence, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()):
                class_id = int(cls)
                if class_id not in target_ids:
                    continue
                detections.append({
                    "native_class": native_names[class_id],
                    "confidence_percent": round(float(confidence) * 100, 2),
                    "box_xyxy": [round(float(v), 2) for v in xyxy],
                    "verification_status": "UNVERIFIED",
                })
        preview_path = preview_dir / image.name
        result.save(filename=str(preview_path))
        rows.append({"image": image.name, "inference_seconds": elapsed, "detections": detections, "preview": str(preview_path)})
    report = {
        "model": "Ultralytics YOLO11n detect",
        "checkpoint": str(model_path),
        "architecture": "YOLO11n object detection",
        "pretraining": "COCO",
        "native_classes_used": [native_names[i] for i in sorted(target_ids)],
        "semantic_status": "not_equivalent_to_wall_vegetation",
        "mapping": None,
        "device": "cpu",
        "images": len(rows),
        "detections": sum(len(row["detections"]) for row in rows),
        "results": rows,
        "accuracy_claim": "None; no verified ground-truth annotations are available.",
        "integration_status": "not_suitable_for_wall_vegetation",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "report.md").write_text(
        "# Local vegetation baseline\n\n"
        "YOLO11n was evaluated locally on CPU using its native COCO `potted plant` class. "
        "That class describes a plant in a pot, not plants growing on or attached to a wall, so no mapping to INSPECTRA `Vegetation` was made.\n\n"
        f"- Images: {len(rows)}\n- Detections: {report['detections']}\n"
        f"- Mean inference time: {sum(r['inference_seconds'] for r in rows) / max(1, len(rows)):.3f} seconds/image\n"
        "- Accuracy: not reported; annotations are unverified.\n- Integration: not suitable.\n",
        encoding="utf-8",
    )
    print(json.dumps({"report": str(output / "report.json"), "images": len(rows), "detections": report["detections"]}))


if __name__ == "__main__":
    main()
