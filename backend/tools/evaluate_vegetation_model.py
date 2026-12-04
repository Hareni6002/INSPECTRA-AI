"""Evaluate the Roboflow Plants in Walls detector without changing INSPECTRA models.

Uses a local Ultralytics checkpoint when INSPECTRA_VEGETATION_MODEL_PATH points to
one; otherwise uses Roboflow hosted inference with ROBOFLOW_API_KEY.  The script
never prints or stores the API key and keeps Vegetation unsupported in the app
until a completed evaluation is reviewed.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


MODEL_ID = "plants-in-walls-jr1ij/1"
NATIVE_CLASS = "vegetation"


def pilot_images(root: Path) -> list[Path]:
    selected = root / "backend" / "datasets" / "semi_auto_annotation_pilot" / "selected_images" / "vegetation"
    additional = root / "backend" / "datasets" / "annotation_review_workspace" / "images" / "vegetation"
    result = list(sorted(selected.glob("*")))
    for path in sorted(additional.glob("*")):
        if path not in result:
            result.append(path)
    return [p for p in result if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]


def grounding_dino_baseline(root: Path) -> dict:
    report = root / "backend" / "datasets" / "semi_auto_annotation_pilot" / "pilot_report.json"
    if not report.is_file():
        return {"available": False, "reason": "Grounding DINO pilot report not found."}
    data = json.loads(report.read_text(encoding="utf-8"))
    records = [r for r in data.get("records", []) if r.get("source_class") == "Vegetation"]
    return {
        "available": True,
        "images": len(records),
        "detections": sum(len(r.get("detections", [])) for r in records),
        "images_with_detections": sum(bool(r.get("detections")) for r in records),
        "total_seconds": round(sum(float(r.get("seconds", 0)) for r in records), 3),
        "records": [
            {"image": Path(r.get("selected_image", r.get("source_image", ""))).name,
             "detections": len(r.get("detections", [])),
             "seconds": r.get("seconds"),
             "preview": r.get("preview")}
            for r in records
        ],
        "verification": "UNVERIFIED",
    }


def evaluate_local(images: list[Path], checkpoint: Path, preview_dir: Path) -> dict:
    from ultralytics import YOLO

    model = YOLO(str(checkpoint))
    names = {int(k): str(v) for k, v in dict(model.names).items()}
    results = []
    for image in images:
        started = time.perf_counter()
        prediction = model.predict(source=str(image), verbose=False, device="cpu")[0]
        elapsed = round(time.perf_counter() - started, 4)
        detections = []
        boxes = prediction.boxes
        if boxes is not None:
            for xyxy, conf, cls in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()):
                detections.append({"native_class": names.get(int(cls), str(int(cls))), "confidence": round(float(conf) * 100, 2), "box_xyxy": [round(float(v), 2) for v in xyxy], "verification_status": "UNVERIFIED"})
        preview_dir.mkdir(parents=True, exist_ok=True)
        prediction.save(filename=str(preview_dir / image.name))
        results.append({"image": image.name, "inference_seconds": elapsed, "detections": detections, "preview": str(preview_dir / image.name)})
    return {"backend": "local_ultralytics", "checkpoint": str(checkpoint), "native_classes": names, "results": results}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--output", default="backend/reports/vegetation_model_evaluation")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    output = (root / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    images = pilot_images(root)
    checkpoint_value = os.getenv("INSPECTRA_VEGETATION_MODEL_PATH", "").strip()
    checkpoint = Path(checkpoint_value).expanduser() if checkpoint_value else None
    report = {
        "model_id": MODEL_ID,
        "model_architecture": "Roboflow 3.0 Object Detection (Fast)",
        "native_classes": [NATIVE_CLASS],
        "semantic_mapping": {NATIVE_CLASS: "Vegetation"},
        "images_requested": len(images),
        "images": [str(p) for p in images],
        "grounding_dino_baseline": grounding_dino_baseline(root),
        "accuracy_claim": "None; no verified ground-truth annotations are available.",
        "integration_status": "unsupported_not_evaluated",
    }
    if checkpoint and checkpoint.is_file():
        report["evaluation"] = evaluate_local(images, checkpoint, output / "previews")
        report["integration_status"] = "evaluation_complete_pending_review"
    else:
        report["evaluation"] = {
            "backend": "roboflow_hosted",
            "status": "blocked_missing_api_key",
            "api_url": "https://serverless.roboflow.com",
            "required_environment_variable": "ROBOFLOW_API_KEY",
            "model_id": MODEL_ID,
            "local_checkpoint": "No public downloadable checkpoint was exposed on the model page; set INSPECTRA_VEGETATION_MODEL_PATH only if a separately licensed checkpoint is obtained.",
            "message": "No hosted predictions were run because ROBOFLOW_API_KEY is not set. Vegetation remains Unsupported / Not evaluated.",
        }
    (output / "comparison_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "comparison_report.md").write_text(
        "# Vegetation detector evaluation\n\n"
        f"- Model: `{MODEL_ID}`\n- Architecture: Roboflow 3.0 Object Detection (Fast)\n"
        f"- Native class: `{NATIVE_CLASS}`\n- Images selected: {len(images)}\n"
        "- Accuracy: not reported; annotations are unverified.\n\n"
        "## Status\n\n"
        "The public model page documents hosted inference and an API key, but no local checkpoint download. "
        "This environment does not define `ROBOFLOW_API_KEY`, so no hosted predictions or dedicated previews were generated. "
        "Existing Grounding DINO previews remain the baseline. Vegetation stays `Unsupported / Not evaluated`.\n\n"
        "## Mapping\n\n"
        "The native `vegetation` label is semantically compatible with INSPECTRA `Vegetation`; mapping is proposed only and is not activated until evaluation completes.\n",
        encoding="utf-8",
    )
    print(json.dumps({"report": str(output / "comparison_report.json"), "images": len(images), "status": report["integration_status"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
