"""Run the integrated specialist detector stack on the existing 25-image pilot."""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.config import Config
from backend.services.detection_service import DetectionService


PILOT = ROOT / "backend" / "datasets" / "semi_auto_annotation_pilot" / "selected_images"
OUT = ROOT / "backend" / "reports" / "integrated_specialist_pilot"


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {OUT}")
    service = DetectionService(
        model_paths=Config.SPECIALIST_MODEL_PATHS,
        confidence=Config.DETECTOR_CONFIDENCE,
        enable_grounding_dino=False,
        enable_sam=False,
    )
    OUT.mkdir(parents=True)
    (OUT / "previews").mkdir()
    rows = []
    counts = defaultdict(Counter)
    total = defaultdict(float)
    for folder in ("corrosion", "crack", "dampness", "spalling", "vegetation"):
        for image in sorted((PILOT / folder).glob("*"), key=lambda p: p.name.lower()):
            if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            started = time.perf_counter()
            preview = OUT / "previews" / f"{folder}__{image.name}"
            result = service.predict(str(image), str(preview))
            wall = time.perf_counter() - started
            for detection in result.get("detections", []):
                key = detection["model_id"]
                counts[key]["detections"] += 1
                counts[key][f"native:{detection['native_class_name']}"] += 1
                if detection.get("mapped_class_name"):
                    counts[key][f"mapped:{detection['mapped_class_name']}"] += 1
            for key, timings in result.get("timings", {}).get("models", {}).items():
                total[key] += float(timings.get("wall_seconds", 0.0))
            rows.append({"source_class": folder.capitalize(), "image": str(image.relative_to(ROOT)), "wall_seconds": round(wall, 4), "result": result})
    report = {
        "status": "COMPLETED",
        "images_requested": 25,
        "images_processed": len(rows),
        "device": "cpu",
        "grounding_dino": "optional and disabled for this specialist integration pilot",
        "classification_model": "best.pt remains separate",
        "class_mapping": {
            "team1_building_defect_detector": {"crack": "Crack", "stairstep_crack": "Crack", "water_seepage": "Dampness"},
            "group4_rc_damage_segmenter": {"rebar_corrosion": "Corrosion", "spalling": "Spalling"},
        },
        "unsupported_or_not_evaluated": ["rebar_exposure", "crushing", "mold", "peeling_paint", "Vegetation"],
        "class_wise_detection_counts": {key: dict(value) for key, value in counts.items()},
        "model_wall_seconds": {key: round(value, 4) for key, value in total.items()},
        "metrics_note": "Detection counts and localization timings only. No accuracy claim is made because the pilot has no verified ground-truth annotations.",
        "images": rows,
    }
    (OUT / "comparison_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(OUT / 'comparison_report.json'), "images": len(rows), "counts": report["class_wise_detection_counts"], "model_wall_seconds": report["model_wall_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
