"""Conservative recovery of rasterized bounding boxes for a 25-image pilot.

This script never edits source images. It writes only to the pilot output folder.
It intentionally rejects image-edge rectangles and ambiguous detections instead of
guessing coordinates.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np


CLASS_NAMES = ["corrosion", "crack", "dampness", "spalling", "vegetation"]
CLASS_IDS = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def sample_five(paths: list[Path]) -> list[Path]:
    """Pick five stable, evenly distributed files from a class."""
    paths = sorted(paths, key=lambda p: p.name.lower())
    if len(paths) <= 5:
        return paths
    indices = np.linspace(0, len(paths) - 1, 5).round().astype(int).tolist()
    return [paths[i] for i in indices]


def class_name_from_folder(folder: Path) -> str:
    match = re.search(r"annotation\s+(.+)$", folder.name, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Unexpected class folder name: {folder.name}")
    return match.group(1).strip().lower()


def color_masks(image: np.ndarray) -> dict[str, np.ndarray]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    masks: dict[str, np.ndarray] = {}
    # Rendered labels/borders in the pilot use saturated red, yellow, or green.
    masks["red"] = cv2.inRange(hsv, (0, 110, 100), (10, 255, 255)) | cv2.inRange(
        hsv, (170, 110, 100), (179, 255, 255)
    )
    masks["yellow"] = cv2.inRange(hsv, (18, 100, 100), (42, 255, 255))
    masks["green"] = cv2.inRange(hsv, (35, 75, 70), (95, 255, 255))
    return masks


def detect_candidates(image: np.ndarray) -> list[dict[str, Any]]:
    height, width = image.shape[:2]
    min_area = max(400.0, width * height * 0.002)
    candidates: list[dict[str, Any]] = []
    kernel = np.ones((3, 3), np.uint8)

    for color, raw_mask in color_masks(image).items():
        mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for stat in stats[1:]:
            x, y, w, h, pixel_count = [int(v) for v in stat]
            area = float(w * h)
            if area < min_area or w < 25 or h < 25:
                continue
            edge_touch = x <= 3 or y <= 3 or x + w >= width - 3 or y + h >= height - 3
            fill_ratio = pixel_count / area if area else 0.0
            if not (0.005 <= fill_ratio <= 0.55):
                continue
            component = mask[y : y + h, x : x + w] > 0
            strip = max(2, min(5, w // 20, h // 20))
            side_coverage = [
                float(component[:strip, :].mean()),
                float(component[-strip:, :].mean()),
                float(component[:, :strip].mean()),
                float(component[:, -strip:].mean()),
            ]
            # Every side needs visible colored support. This avoids treating a
            # naturally colored patch or a merged text fragment as a box.
            if min(side_coverage) < 0.12:
                continue
            candidates.append(
                {
                    "color": color,
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                    "area": area,
                    "fill_ratio": round(fill_ratio, 4),
                    "side_coverage": [round(v, 3) for v in side_coverage],
                    "edge_touch": edge_touch,
                }
            )

    # Remove nested/duplicate candidates from thick borders and label rectangles.
    candidates.sort(key=lambda c: c["area"], reverse=True)
    kept: list[dict[str, Any]] = []
    for candidate in candidates:
        cx = candidate["x"] + candidate["w"] / 2
        cy = candidate["y"] + candidate["h"] / 2
        duplicate = False
        for prior in kept:
            px = prior["x"] + prior["w"] / 2
            py = prior["y"] + prior["h"] / 2
            intersection_x = max(0, min(candidate["x"] + candidate["w"], prior["x"] + prior["w"]) - max(candidate["x"], prior["x"]))
            intersection_y = max(0, min(candidate["y"] + candidate["h"], prior["y"] + prior["h"]) - max(candidate["y"], prior["y"]))
            intersection = intersection_x * intersection_y
            union = candidate["area"] + prior["area"] - intersection
            if union and intersection / union > 0.75 and abs(cx - px) < 0.03 * width and abs(cy - py) < 0.03 * height:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)

    return sorted(kept, key=lambda c: (c["y"], c["x"]))


def classify(candidates: list[dict[str, Any]]) -> tuple[str, str]:
    if not candidates:
        return "failed", "No reliable colored rectangular border detected."
    if len(candidates) > 20:
        return "uncertain", f"Detected {len(candidates)} candidates; too many for conservative acceptance."
    if any(c["edge_touch"] for c in candidates):
        return "uncertain", "At least one candidate touches the image edge; boundary is not fully reliable."
    # A candidate is accepted only when its geometry is unambiguous.
    weak = [c for c in candidates if c["fill_ratio"] < 0.008 or c["w"] < 35 or c["h"] < 35]
    if weak or len(candidates) > 8:
        return "uncertain", f"Detected {len(candidates)} candidates with weak/ambiguous geometry."
    return "successful", f"Detected {len(candidates)} reliable rectangle(s)."


def yolo_line(candidate: dict[str, Any], width: int, height: int, class_id: int) -> str:
    xc = (candidate["x"] + candidate["w"] / 2) / width
    yc = (candidate["y"] + candidate["h"] / 2) / height
    w = candidate["w"] / width
    h = candidate["h"] / height
    return f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("backend/datasets/annotations"))
    parser.add_argument("--output", type=Path, default=Path("backend/datasets/recovered_pilot"))
    args = parser.parse_args()

    dataset = args.dataset.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for subdir in ("labels", "verification/successful", "verification/uncertain", "verification/failed"):
        (output / subdir).mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "dataset": str(dataset),
        "output": str(output),
        "selection": "five evenly spaced files after case-insensitive filename sort per class",
        "classes": {},
        "totals": {"selected": 0, "successful": 0, "uncertain": 0, "failed": 0, "recovered_boxes": 0},
    }

    for folder in sorted(p for p in dataset.iterdir() if p.is_dir()):
        class_name = class_name_from_folder(folder)
        if class_name not in CLASS_IDS:
            continue
        paths = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        selected = sample_five(paths)
        class_report: list[dict[str, Any]] = []
        for source in selected:
            image = cv2.imread(str(source), cv2.IMREAD_COLOR)
            record: dict[str, Any] = {"image": str(source), "class": class_name}
            if image is None:
                status, reason, candidates = "failed", "OpenCV could not decode image.", []
            else:
                candidates = detect_candidates(image)
                status, reason = classify(candidates)
            record.update({"status": status, "reason": reason, "candidate_count": len(candidates), "boxes": candidates})
            class_report.append(record)

            if image is not None:
                overlay = image.copy()
                box_color = (0, 180, 0) if status == "successful" else ((0, 165, 255) if status == "uncertain" else (0, 0, 255))
                for candidate in candidates:
                    x, y, w, h = candidate["x"], candidate["y"], candidate["w"], candidate["h"]
                    cv2.rectangle(overlay, (x, y), (x + w, y + h), box_color, 2)
                cv2.putText(overlay, f"{status}: {len(candidates)} candidate(s)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, box_color, 2, cv2.LINE_AA)
                verification_path = output / "verification" / status / f"{class_name}__{source.stem}.jpg"
                cv2.imwrite(str(verification_path), overlay)

            if status == "successful" and image is not None:
                label_path = output / "labels" / f"{class_name}__{source.stem}.txt"
                label_path.write_text("\n".join(yolo_line(c, image.shape[1], image.shape[0], CLASS_IDS[class_name]) for c in candidates) + "\n", encoding="utf-8")

        report["classes"][class_name] = class_report
        report["totals"]["selected"] += len(class_report)
        for record in class_report:
            report["totals"][record["status"]] += 1
            if record["status"] == "successful":
                report["totals"]["recovered_boxes"] += record["candidate_count"]

    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    totals = report["totals"]
    readme = "# Pilot annotation recovery\n\n"
    readme += f"Source dataset: `{dataset}`\n\n"
    readme += "This pilot selected five evenly spaced images per class after case-insensitive filename sorting. OpenCV detected saturated colored border components and accepted only fully bounded, geometrically supported rectangles. Image-edge candidates were marked uncertain; full-image borders were never converted into labels.\n\n"
    readme += f"- Selected: {totals['selected']}\n- Successful: {totals['successful']}\n- Uncertain: {totals['uncertain']}\n- Failed: {totals['failed']}\n- Recovered YOLO boxes: {totals['recovered_boxes']}\n\n"
    readme += "Successful labels are in `labels/`; overlay verification images are in `verification/successful/`, `verification/uncertain/`, and `verification/failed/`. The full per-image record is in `report.json`.\n"
    (output / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(report["totals"], indent=2))
    for class_name, records in report["classes"].items():
        print(class_name, {status: sum(r["status"] == status for r in records) for status in ("successful", "uncertain", "failed")})


if __name__ == "__main__":
    main()
