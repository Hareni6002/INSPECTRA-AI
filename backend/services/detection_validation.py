"""Evidence gates for specialist detector candidates.

These are conservative review gates, not accuracy claims or ground truth.
Candidates are retained separately with their native class and rejection
reason; only accepted candidates are rendered and used for severity/reporting.
"""
from __future__ import annotations

from typing import Any


# The specialist pilot has no verified ground truth, so these values are
# explicitly operational acceptance gates. They must not be described as
# precision/recall-calibrated thresholds until a verified validation set exists.
CLASS_RULES: dict[tuple[str, str], dict[str, Any]] = {
    ("group4_rc_damage_segmenter", "rebar_corrosion"): {
        "min_confidence": 0.45,
        "edge_touch_min_confidence": 0.55,
    },
    ("group4_rc_damage_segmenter", "spalling"): {"min_confidence": 0.35},
    ("group4_rc_damage_segmenter", "crack"): {"min_confidence": 0.35},
    ("team1_building_defect_detector", "crack"): {"min_confidence": 0.35},
    ("team1_building_defect_detector", "stairstep_crack"): {"min_confidence": 0.35},
    ("team1_building_defect_detector", "water_seepage"): {"min_confidence": 0.35},
    ("vegetation_wall_detector", "vegetation"): {"min_confidence": 0.30},
}


def _ratio(value: Any, denominator: float) -> float:
    try:
        return max(0.0, float(value)) / max(1.0, denominator)
    except (TypeError, ValueError):
        return 0.0


def validate_candidate(candidate: dict[str, Any], image_width: int, image_height: int) -> dict[str, Any]:
    """Annotate one native candidate without changing its source values."""
    item = dict(candidate)
    model_id = str(item.get("model_id") or "")
    native = str(item.get("native_class_name") or "").strip().lower()
    confidence = float(item.get("confidence") or 0.0) / 100.0
    x1, y1, x2, y2 = [float(v) for v in item.get("box_xyxy", [0, 0, 0, 0])]
    image_area = max(1.0, float(image_width) * float(image_height))
    box_area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / image_area
    segmentation = item.get("segmentation") or {}
    mask_area_ratio = segmentation.get("mask_area_ratio")
    if mask_area_ratio is None:
        mask_area_ratio = item.get("mask_area_ratio")
    try:
        mask_area_ratio = float(mask_area_ratio) if mask_area_ratio is not None else None
    except (TypeError, ValueError):
        mask_area_ratio = None
    rule = CLASS_RULES.get((model_id, native), {"min_confidence": 0.30, "max_box_area_ratio": 0.90})
    reasons: list[str] = []
    if confidence < float(rule["min_confidence"]):
        reasons.append(f"confidence_below_{float(rule['min_confidence']) * 100:.0f}%_class_gate")
    if box_area_ratio > float(rule.get("max_box_area_ratio", 1.0)):
        reasons.append("box_area_too_large")
    if mask_area_ratio is not None and mask_area_ratio > float(rule.get("max_mask_area_ratio", 1.0)):
        reasons.append("mask_area_too_large")
    touches_edge = x1 <= 1 or y1 <= 1 or x2 >= image_width - 1 or y2 >= image_height - 1
    if touches_edge and confidence < float(rule.get("edge_touch_min_confidence", 0.0)):
        reasons.append("low_confidence_edge_touching_candidate")
    item["validation_status"] = "accepted" if not reasons else "rejected"
    item["validation_reasons"] = reasons
    item["validation_rule"] = {"model_id": model_id, "native_class_name": native, **rule}
    item["validation_note"] = "Operational review gate only; not calibrated against verified ground truth."
    return item


def validate_candidates(candidates: list[dict[str, Any]], image_width: int, image_height: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    annotated = [validate_candidate(item, image_width, image_height) for item in candidates]
    return [item for item in annotated if item["validation_status"] == "accepted"], [item for item in annotated if item["validation_status"] != "accepted"]
