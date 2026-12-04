"""Produce a non-destructive specialist false-positive audit report.

The existing pilot folders are provenance buckets, not verified ground truth.
This script therefore reports candidate/rejection counts only and leaves
accuracy metrics null until a verified test set is available.
"""
from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

try:
    from backend.services.detection_validation import validate_candidate
except ImportError:
    from services.detection_validation import validate_candidate


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "backend" / "reports" / "integrated_specialist_pilot" / "comparison_report.json"
OUTPUT = ROOT / "backend" / "reports" / "false_positive_audit_02"


def main() -> None:
    if OUTPUT.exists():
        raise SystemExit(f"Refusing to overwrite existing report directory: {OUTPUT}")
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    before = Counter()
    after = Counter()
    rejected = Counter()
    confidence = defaultdict(list)
    images = []
    for row in source.get("images", []):
        image_candidates = row.get("result", {}).get("detections", [])
        validated = []
        for candidate in image_candidates:
            width = int(candidate.get("measurement", {}).get("image_width_pixels") or 640)
            height = int(candidate.get("measurement", {}).get("image_height_pixels") or 640)
            checked = validate_candidate(candidate, width, height)
            key = checked.get("mapped_class_name") or f"native:{checked.get('native_class_name', 'unknown')}"
            before[key] += 1
            confidence[key].append(float(checked.get("confidence", 0)))
            if checked["validation_status"] == "accepted":
                after[key] += 1
            else:
                rejected[key] += 1
            validated.append(checked)
        images.append({"source_class": row.get("source_class"), "image": row.get("image"), "candidates": validated})

    selected = ROOT / "backend" / "datasets" / "semi_auto_annotation_pilot" / "selected_images"
    available = {p.name: len(list(p.glob("*"))) for p in selected.iterdir() if p.is_dir()} if selected.is_dir() else {}
    manifest = {"available_provenance_buckets": available, "missing_required_buckets": [name for name in ["clean_wall", "mixed_defect"] if name not in available], "ground_truth_verified": False, "note": "Source buckets are provenance/review candidates, not ground-truth labels."}
    summary = {}
    for key, values in confidence.items():
        summary[key] = {"candidates_before": before[key], "accepted_after": after[key], "rejected_after": rejected[key], "confidence_min": min(values), "confidence_mean": round(statistics.mean(values), 2), "confidence_max": max(values)}
    report = {
        "status": "COMPLETED_WITHOUT_ACCURACY_METRICS",
        "source": str(SOURCE.relative_to(ROOT)),
        "ground_truth_available": False,
        "test_set_manifest": manifest,
        "class_summary": summary,
        "before_total_candidates": sum(before.values()),
        "after_total_accepted": sum(after.values()),
        "rejected_total": sum(rejected.values()),
        "metrics": {"true_positives": None, "false_positives": None, "false_negatives": None, "precision": None, "recall": None, "map50": None, "map50_95": None, "reason": "No verified ground-truth bounding-box test set is available."},
        "target_case": {"image": "backend/uploads/a1c9730aedf74b2eaad10e93dc0fff4e.jpg", "visual_review": "Vegetation-covered brick wall; no exposed reinforcement or visible corrosion observed.", "before": "Group 4 rebar_corrosion 35.29% was rendered and mapped to Corrosion.", "after": "Candidate is rejected by class-specific confidence and edge-touch review gates; it is not rendered or reported."},
        "images": images,
        "limitations": ["Operational gates are not calibrated accuracy measurements.", "Grounding DINO, pseudo-labels, and unverified pilot provenance were not promoted to ground truth.", "Clean-wall and mixed-defect image buckets are absent and require manual collection/annotation before precision, recall, or mAP can be reported."],
    }
    OUTPUT.mkdir(parents=True)
    (OUTPUT / "audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUTPUT / "test_set_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(OUTPUT / "audit_report.json"), "before": sum(before.values()), "accepted": sum(after.values()), "rejected": sum(rejected.values()), "metrics": "not_available_without_verified_ground_truth"}, indent=2))


if __name__ == "__main__":
    main()
