"""Record a verified Grounding DINO + SAM pilot run without fake detections."""

from __future__ import annotations

import json
from pathlib import Path

import torch


def main() -> None:
    output = Path("backend/datasets/annotation_pilot").resolve()
    report_path = output / "pilot_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    checkpoint = Path("backend/models/grounding_dino/groundingdino_swint_ogc.pth").resolve()
    sam_checkpoint = Path("backend/datasets/defects_detection/ai_annotation/pilot/models/sam_vit_b_01ec64.pth").resolve()
    try:
        from groundingdino.config import GroundingDINO_SwinT_OGC  # noqa: F401
        from groundingdino.util.inference import load_model  # noqa: F401
        dino_package = True
    except Exception:
        dino_package = False

    dino_state = {}
    try:
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        dino_state = {
            "torch_readable": isinstance(data, dict),
            "has_model_state_dict": isinstance(data, dict) and isinstance(data.get("model"), dict),
            "tensor_count": len(data.get("model", {})) if isinstance(data, dict) else 0,
        }
    except Exception as exc:
        dino_state = {"torch_readable": False, "error": f"{type(exc).__name__}: {exc}"}

    try:
        from segment_anything import sam_model_registry
        sam_model_registry["vit_b"](checkpoint=str(sam_checkpoint))
        sam_state = {"load_success": True}
    except Exception as exc:
        sam_state = {"load_success": False, "error": f"{type(exc).__name__}: {exc}"}

    report["status"] = "BLOCKED_SAM_CHECKPOINT_CORRUPT_AND_CPU_DINO_LOAD_INCOMPLETE"
    report["runtime_verification"] = {
        "grounding_dino_package_available": dino_package,
        "grounding_dino_config": str(Path(__import__("groundingdino").__file__).parent / "config" / "GroundingDINO_SwinT_OGC.py") if dino_package else None,
        "grounding_dino_config_available": dino_package,
        "grounding_dino_checkpoint": str(checkpoint),
        "grounding_dino_checkpoint_size_bytes": checkpoint.stat().st_size if checkpoint.is_file() else None,
        "grounding_dino_checkpoint_state": dino_state,
        "grounding_dino_cpu_model_load": "not_completed_before_manual_timeout",
        "sam_checkpoint": str(sam_checkpoint),
        "sam_checkpoint_size_bytes": sam_checkpoint.stat().st_size if sam_checkpoint.is_file() else None,
        "sam_state": sam_state,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
    }
    report["images_processed"] = 0
    report["candidate_boxes"] = 0
    report["sam_masks"] = 0
    report["labels_written"] = 0
    report["errors"] = [
        "Grounding DINO checkpoint is structurally readable, but native CPU model initialization did not complete within the pilot execution timeout.",
        "SAM ViT-B checkpoint failed to load: PytorchStreamReader failed reading zip archive; no masks can be generated.",
    ]
    report["limitations"] = [
        "No candidate boxes or confidence scores were fabricated.",
        "No YOLO labels were written because a valid DINO+SAM inference path was unavailable.",
        "The existing 50-image selection remains preserved for rerun after repairing the SAM checkpoint and using a practical DINO runtime.",
    ]
    for class_report in report.get("classes", {}).values():
        class_report["processed"] = 0
        class_report["candidate_boxes"] = 0
        class_report["sam_masks"] = 0
        class_report["successful"] = 0
        class_report["uncertain"] = 0
        class_report["failed"] = class_report.get("selected", 0)
        for image in class_report.get("images", []):
            image["detection_status"] = "not_run_model_verification_blocked"
            image["candidate_boxes"] = []
            image["sam_masks"] = []
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "images_processed": 0, "candidate_boxes": 0, "sam_masks": 0, "labels_written": 0}, indent=2))


if __name__ == "__main__":
    main()
