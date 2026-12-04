"""Evaluate two Hugging Face building-defect checkpoints on the existing 25-image pilot.

Writes only to a new report directory. Native model labels are preserved; mapped labels
are an additional field and are intentionally conservative.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from PIL import Image, ImageDraw
from huggingface_hub import hf_hub_download
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "backend" / "datasets" / "semi_auto_annotation_pilot"
IMAGES = PILOT / "selected_images"
OUT = ROOT / "backend" / "reports" / "hf_building_defect_models"
MODELS = OUT / "models"
NATIVE_CLASSES = {
    "group4_rc_damage_segmenter": ["crack", "spalling", "rebar_exposure", "rebar_corrosion", "crushing"],
    "team1_building_defect_detector": ["crack", "mold", "peeling_paint", "stairstep_crack", "water_seepage"],
}
MAPPINGS = {
    "group4_rc_damage_segmenter": {
        "crack": "Crack", "spalling": "Spalling", "rebar_corrosion": "Corrosion",
        "rebar_exposure": None, "crushing": None,
    },
    "team1_building_defect_detector": {
        "crack": "Crack", "stairstep_crack": "Crack", "water_seepage": "Dampness",
        "mold": None, "peeling_paint": None,
    },
}
MODEL_SPECS = {
    "group4_rc_damage_segmenter": {
        "repo": "iaac-maai/day4-group4-rc-damage-segmentation",
        "filename": "model.pt", "threshold": 0.30,
    },
    "team1_building_defect_detector": {
        "repo": "iaac-maai/day4-team1-building-defect-detector",
        "filename": "model.pt", "threshold": 0.15,
    },
}


def images_and_dino() -> tuple[list[tuple[str, Path]], dict[str, str]]:
    selected = []
    for folder in ["corrosion", "crack", "dampness", "spalling", "vegetation"]:
        for path in sorted((IMAGES / folder).glob("*"), key=lambda p: p.name.lower()):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                selected.append((folder.capitalize(), path))
    dino = {}
    report_path = PILOT / "pilot_report.json"
    if report_path.exists():
        for record in json.loads(report_path.read_text(encoding="utf-8"))["records"]:
            dino[Path(record["selected_image"]).name] = record.get("preview")
    return selected, dino


def save_side_by_side(source: Path, dino_preview: str | None, rendered: dict[str, Image.Image], target: Path) -> None:
    panels = [("source", Image.open(source).convert("RGB"))]
    if dino_preview:
        candidate = ROOT / dino_preview
        if candidate.exists():
            panels.append(("Grounding DINO + SAM", Image.open(candidate).convert("RGB")))
    panels.extend(rendered.items())
    height = 420
    thumbs = []
    for title, image in panels:
        ratio = height / image.height
        thumb = image.resize((max(1, int(image.width * ratio)), height))
        canvas = Image.new("RGB", (thumb.width, height + 30), "white")
        canvas.paste(thumb, (0, 30))
        ImageDraw.Draw(canvas).text((5, 7), title, fill="black")
        thumbs.append(canvas)
    combined = Image.new("RGB", (sum(x.width for x in thumbs), height + 30), "white")
    x = 0
    for thumb in thumbs:
        combined.paste(thumb, (x, 0))
        x += thumb.width
    combined.save(target, quality=88)


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {OUT}")
    MODELS.mkdir(parents=True)
    (OUT / "previews").mkdir(parents=True)
    selected, dino_previews = images_and_dino()
    downloaded = {}
    models = {}
    for key, spec in MODEL_SPECS.items():
        path = hf_hub_download(spec["repo"], spec["filename"], local_dir=str(MODELS / key))
        downloaded[key] = str(Path(path).relative_to(ROOT))
        models[key] = YOLO(path)

    records = []
    model_stats = {key: {"images": 0, "detections": 0, "mapped_detections": 0, "wall_seconds": 0.0, "ultralytics_inference_ms": 0.0} for key in MODEL_SPECS}
    for source_class, image_path in selected:
        rendered = {}
        model_results = {}
        for key, model in models.items():
            threshold = MODEL_SPECS[key]["threshold"]
            started = time.perf_counter()
            result = model.predict(source=str(image_path), task="segment" if key.startswith("group4") else "detect", device="cpu", imgsz=640, conf=threshold, verbose=False)[0]
            wall = time.perf_counter() - started
            detections = []
            if result.boxes is not None:
                for i, box in enumerate(result.boxes):
                    native_id = int(box.cls[0])
                    native = str(result.names[native_id])
                    xyxy = [round(float(v), 3) for v in box.xyxy[0].tolist()]
                    mapped = MAPPINGS[key].get(native)
                    item = {
                        "native_class_id": native_id,
                        "native_class_name": native,
                        "mapped_inspectra_class": mapped,
                        "mapping_basis": "semantic equivalence" if mapped else "unsupported or not equivalent",
                        "confidence": round(float(box.conf[0]), 6),
                        "box_xyxy": xyxy,
                        "box_normalized": [round(xyxy[0] / result.orig_shape[1], 6), round(xyxy[1] / result.orig_shape[0], 6), round(xyxy[2] / result.orig_shape[1], 6), round(xyxy[3] / result.orig_shape[0], 6)],
                    }
                    if result.masks is not None and i < len(result.masks.data):
                        item["has_mask"] = True
                    detections.append(item)
            rendered[key] = Image.fromarray(result.plot()[:, :, ::-1])
            model_results[key] = {
                "status": "detected" if detections else "no_detections",
                "confidence_threshold": threshold,
                "detections": detections,
                "wall_seconds": round(wall, 6),
                "ultralytics_speed_ms": {k: round(float(v), 3) for k, v in (result.speed or {}).items()},
            }
            model_stats[key]["images"] += 1
            model_stats[key]["detections"] += len(detections)
            model_stats[key]["mapped_detections"] += sum(x["mapped_inspectra_class"] is not None for x in detections)
            model_stats[key]["wall_seconds"] += wall
            model_stats[key]["ultralytics_inference_ms"] += float((result.speed or {}).get("inference", 0.0))
        preview = OUT / "previews" / f"{source_class.lower()}__{image_path.name}"
        save_side_by_side(image_path, dino_previews.get(image_path.name), rendered, preview)
        records.append({
            "source_class": source_class,
            "image": str(image_path.relative_to(ROOT)),
            "models": model_results,
            "side_by_side_preview": str(preview.relative_to(ROOT)),
        })

    for stat in model_stats.values():
        stat["wall_seconds"] = round(stat["wall_seconds"], 6)
        stat["ultralytics_inference_ms"] = round(stat["ultralytics_inference_ms"], 3)
    report = {
        "status": "COMPLETED",
        "images_requested": 25,
        "images_processed": len(records),
        "device": "cpu",
        "python_environment": {"python": "3.14.3", "ultralytics": "8.4.212", "torch": "2.15.0+cpu"},
        "inspected_repositories": {key: spec["repo"] for key, spec in MODEL_SPECS.items()},
        "checkpoints": downloaded,
        "native_classes": NATIVE_CLASSES,
        "semantic_mapping": MAPPINGS,
        "unsupported_or_unmapped_classes": {
            "group4_rc_damage_segmenter": ["rebar_exposure", "crushing"],
            "team1_building_defect_detector": ["mold", "peeling_paint"],
        },
        "metrics_note": "This is an inference and visual-localization pilot only. No accuracy, precision, recall, AP or IoU is claimed because the 25 pilot images do not have verified ground-truth boxes.",
        "model_stats": model_stats,
        "images": records,
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(OUT / "report.json"), "model_stats": model_stats}, indent=2))


if __name__ == "__main__":
    main()
