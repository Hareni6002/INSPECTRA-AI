"""Preliminary, pixel-based defect measurement and screening rules.

These measurements are image-space estimates only. They are not millimetres,
structural engineering measurements, or a safety assessment.
"""
from __future__ import annotations

import os
from typing import Any


DEFAULT_RULES = {"corrosion": "High", "crack": "Moderate", "spalling": "High", "vegetation": "Unsupported / Not evaluated", "dampness": "Moderate"}
SEVERITY_ORDER = {"Low": 0, "Moderate": 1, "High": 2, "Critical": 3}

# Thresholds are percentages of the image area used for preliminary triage only.
AREA_THRESHOLDS = {
    "corrosion": (1.0, 5.0, 15.0),
    "crack": (0.5, 2.0, 8.0),
    "dampness": (2.0, 8.0, 20.0),
    "spalling": (1.0, 5.0, 15.0),
}

RECOMMENDATIONS = {
    "corrosion": "Photograph the affected steel/concrete at closer range and arrange qualified inspection of corrosion extent, section loss, and moisture source.",
    "crack": "Capture high-resolution views from multiple angles and arrange qualified inspection; pixel size cannot establish crack width, depth, or structural significance.",
    "dampness": "Investigate the water source, drainage, and moisture conditions; arrange qualified inspection for concealed damage or microbial growth.",
    "spalling": "Restrict interpretation to visual screening and arrange qualified inspection of delamination, loose material, and any exposed reinforcement.",
}


def _polygon_area(points: list[list[float]] | None) -> float | None:
    if not points or len(points) < 3:
        return None
    area = 0.0
    for first, second in zip(points, points[1:] + points[:1]):
        area += float(first[0]) * float(second[1]) - float(second[0]) * float(first[1])
    return abs(area) / 2.0


def measure_detection(detection: dict[str, Any], image_width: int, image_height: int) -> dict[str, Any]:
    """Return image-space measurements for one detector prediction."""
    x1, y1, x2, y2 = [float(value) for value in detection.get("box_xyxy", [0, 0, 0, 0])]
    box_width = max(0.0, x2 - x1)
    box_height = max(0.0, y2 - y1)
    box_area = box_width * box_height
    image_area = max(1.0, float(image_width) * float(image_height))
    segmentation = detection.get("segmentation") or {}
    mask_area = detection.get("mask_area_pixels")
    if mask_area is None:
        mask_area = segmentation.get("mask_area_pixels")
    if mask_area is None:
        mask_area = _polygon_area(segmentation.get("mask_polygon"))
    mask_area = float(mask_area) if mask_area is not None else None
    affected_area = mask_area if mask_area is not None else box_area
    return {
        "image_width_pixels": int(image_width),
        "image_height_pixels": int(image_height),
        "box_width_pixels": round(box_width, 2),
        "box_height_pixels": round(box_height, 2),
        "box_area_pixels": round(box_area, 2),
        "box_area_percent": round(box_area / image_area * 100.0, 4),
        "mask_available": mask_area is not None or bool(detection.get("segmentation_available")),
        "mask_area_pixels": round(mask_area, 2) if mask_area is not None else None,
        "mask_area_percent": round(mask_area / image_area * 100.0, 4) if mask_area is not None else None,
        "affected_area_basis": "segmentation_mask" if mask_area is not None else "bounding_box",
        "affected_area_pixels": round(affected_area, 2),
        "affected_area_percent": round(affected_area / image_area * 100.0, 4),
        "calibrated": False,
        "physical_unit": "pixels only; no millimetre conversion without calibration",
    }


def _configured_rules() -> dict[str, str]:
    rules = dict(DEFAULT_RULES)
    for item in os.getenv("INSPECTRA_SEVERITY_RULES", "").split(","):
        if ":" in item:
            key, value = (part.strip().lower() for part in item.split(":", 1))
            normalized = {"medium": "Moderate", "moderate": "Moderate"}.get(value, value.capitalize())
            if normalized in {"Low", "Moderate", "High", "Critical", "Unsupported / Not evaluated"}:
                rules[key] = normalized
    return rules


def assess_severity(defect: str, measurement: dict[str, Any] | None = None) -> str:
    """Assess a defect using area thresholds, or preserve the legacy fallback."""
    key = str(defect or "").strip().lower()
    if key == "vegetation":
        return "Unsupported / Not evaluated"
    if measurement is None:
        return _configured_rules().get(key, "Moderate")
    thresholds = AREA_THRESHOLDS.get(key)
    if not thresholds:
        return _configured_rules().get(key, "Unsupported / Not evaluated")
    area = float(measurement.get("affected_area_percent") or 0.0)
    if area < thresholds[0]:
        return "Low"
    if area < thresholds[1]:
        return "Moderate"
    if area < thresholds[2]:
        return "High"
    return "Critical"


def assess_detection_results(detections: list[dict[str, Any]], image_width: int, image_height: int, primary_defect: str | None = None) -> dict[str, Any]:
    """Enrich detections with measurements and preliminary recommendations."""
    enriched = []
    supported_severities = []
    for original in detections:
        item = dict(original)
        measurement = measure_detection(item, image_width, image_height)
        mapped = item.get("mapped_class_name") or item.get("class_name")
        key = str(mapped or "").strip().lower()
        severity = assess_severity(key, measurement)
        item["measurement"] = measurement
        item["preliminary_severity"] = severity
        item["severity_status"] = "preliminary_pixel_screening" if severity in SEVERITY_ORDER else "unsupported/not_evaluated"
        item["recommendation"] = RECOMMENDATIONS.get(key, "No defect-specific recommendation is provided because this native class is unsupported for the five-class INSPECTRA severity screen.")
        if severity in SEVERITY_ORDER:
            supported_severities.append(severity)
        enriched.append(item)
    primary_key = str(primary_defect or "").strip().lower()
    if supported_severities:
        overall = max(supported_severities, key=lambda value: SEVERITY_ORDER[value])
    elif primary_key == "vegetation":
        overall = "Unsupported / Not evaluated"
    else:
        overall = assess_severity(primary_key)
    return {
        "overall_severity": overall,
        "severity_basis": "preliminary pixel-area screening; not calibrated and not engineering-grade",
        "calibration_status": "not_calibrated",
        "image_width_pixels": int(image_width),
        "image_height_pixels": int(image_height),
        "recommendations": sorted({item["recommendation"] for item in enriched}),
        "detections": enriched,
        "disclaimer": "Pixel measurements are not millimetres and do not establish structural safety, damage depth, severity, or compliance. Qualified engineer review is required.",
    }
