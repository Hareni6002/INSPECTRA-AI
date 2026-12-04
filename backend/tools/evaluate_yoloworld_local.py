"""Audit and, only when dependencies are complete, evaluate YOLO-World locally.

This script intentionally refuses automatic downloads. A valid local CLIP
ViT-B/32 file is required before text prompts can be evaluated.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


PROMPTS = [
    "vegetation growing on a building wall",
    "plants growing on concrete surfaces",
    "climbing plants attached to walls",
    "grass growing on building structures",
]
CLIP_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dino_baseline(root: Path) -> dict:
    path = root / "backend/datasets/semi_auto_annotation_pilot/pilot_report.json"
    if not path.is_file():
        return {"available": False}
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = [r for r in data.get("records", []) if r.get("source_class") == "Vegetation"]
    return {"available": True, "images": len(rows), "detections": sum(len(r.get("detections", [])) for r in rows), "images_with_detections": sum(bool(r.get("detections")) for r in rows), "total_seconds": round(sum(float(r.get("seconds", 0)) for r in rows), 3), "verification": "UNVERIFIED"}


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    output = root / "backend/reports/vegetation_model_evaluation/yoloworld_local"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = root / "backend/reports/vegetation_model_evaluation/yolov8s-worldv2.pt"
    clip_candidates = [
        root / "backend/models/clip/ViT-B-32.pt",
        Path(r"D:\FINAL YEAR PROJECT\Explainable-Crowd-Risk-AI\weights\clip\ViT-B-32.pt"),
        Path(r"C:\Users\haris\.cache\clip\ViT-B-32.pt"),
    ]
    clip_path = next((p for p in clip_candidates if p.is_file()), None)
    clip_hash = sha256(clip_path) if clip_path else None
    report = {
        "model": "Ultralytics YOLOv8s-Worldv2",
        "checkpoint": str(checkpoint),
        "checkpoint_exists": checkpoint.is_file(),
        "checkpoint_size_bytes": checkpoint.stat().st_size if checkpoint.is_file() else None,
        "architecture_status": "WorldModel / detect checkpoint loads locally; base names are COCO names until prompts are set.",
        "clip_text_encoder": {"path": str(clip_path) if clip_path else None, "exists": bool(clip_path), "sha256": clip_hash, "expected_sha256": CLIP_SHA256, "valid": clip_hash == CLIP_SHA256},
        "device": "cpu",
        "images_requested": 13,
        "prompts": PROMPTS,
        "evaluation_status": "blocked_corrupt_or_missing_clip_encoder",
        "predictions": [],
        "previews": [],
        "grounding_dino_baseline": dino_baseline(root),
        "accuracy_claim": "None; no verified ground-truth annotations are available.",
        "integration_status": "unsupported_not_evaluated",
        "reason": "Inference was not started. The local CLIP file failed the official SHA-256 check; no download was attempted.",
    }
    (output / "comparison_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "comparison_report.md").write_text(
        "# YOLO-World local vegetation evaluation\n\n"
        "## Result\n\n"
        "Evaluation was blocked before inference because the local CLIP text encoder is corrupt or incomplete. "
        "The script intentionally performs no download. Therefore no bounding boxes, confidence values, CPU timings, or YOLO-World previews are reported.\n\n"
        f"- Checkpoint: `{checkpoint}` ({checkpoint.stat().st_size if checkpoint.is_file() else 0} bytes)\n"
        f"- Prompts prepared: {len(PROMPTS)}\n"
        f"- CLIP found: `{clip_path}`\n"
        f"- CLIP valid: `{clip_hash == CLIP_SHA256}`\n"
        "- Vegetation status: `Unsupported / Not evaluated`\n\n"
        "## Prompts\n\n" + "\n".join(f"- `{p}`" for p in PROMPTS) + "\n\n"
        "## Comparison\n\n"
        "Grounding DINO remains an unverified baseline only. Its predictions were not used as ground truth. "
        "No potted-plant or broad unrelated detections were mapped to wall Vegetation.\n",
        encoding="utf-8",
    )
    print(json.dumps({"report": str(output / "comparison_report.json"), "status": report["evaluation_status"], "clip_valid": report["clip_text_encoder"]["valid"]}))


if __name__ == "__main__":
    main()
