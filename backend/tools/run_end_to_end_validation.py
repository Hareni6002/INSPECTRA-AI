"""Read-only validation harness for the existing INSPECTRA AI stack.

Uses a temporary upload/database/report area, real local checkpoints, and existing
pilot images. It does not modify source datasets or model checkpoints.
"""
from __future__ import annotations

import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

from PIL import Image
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app import create_app
from backend.config import Config


PILOT = ROOT / "backend" / "datasets" / "semi_auto_annotation_pilot" / "selected_images"
OUT = ROOT / "backend" / "reports" / "end_to_end_validation"


class ValidationConfig(Config):
    pass


def image_bytes(path: Path) -> io.BytesIO:
    return io.BytesIO(path.read_bytes())


def main() -> None:
    if OUT.exists() and (OUT / "end_to_end_test_report.json").exists():
        raise SystemExit(f"Refusing to overwrite existing report: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    screenshots = OUT / "screenshots"
    screenshots.mkdir(exist_ok=True)
    for source in [
        ROOT / "backend" / "reports" / "inspection_e0f10eb092bf44938f6197b7d79e74ad_page1.png",
        ROOT / "backend" / "reports" / "integrated_specialist_pilot" / "previews" / "crack__IMG_6615_36.jpg",
        ROOT / "backend" / "reports" / "integrated_specialist_pilot" / "previews" / "dampness__IMG-20250703-WA0008_jpg.rf.a7f7f1c5b5bd81418173455c61de466f.jpg",
    ]:
        if source.exists():
            shutil.copy2(source, screenshots / source.name)

    with tempfile.TemporaryDirectory(prefix="inspectra_e2e_", ignore_cleanup_errors=True) as temp:
        temp_path = Path(temp)
        ValidationConfig.UPLOAD_DIR = str(temp_path / "uploads")
        ValidationConfig.REPORT_DIR = str(temp_path / "reports")
        ValidationConfig.DATABASE_DIR = str(temp_path / "database")
        ValidationConfig.DATABASE_PATH = str(temp_path / "database" / "test.sqlite3")
        app = create_app(ValidationConfig)
        client = app.test_client()

        cases = []
        selected = {
            "Corrosion": sorted((PILOT / "corrosion").glob("*.jpg"), key=lambda p: p.name.lower())[0],
            "Crack": sorted((PILOT / "crack").glob("*.jpg"), key=lambda p: p.name.lower())[0],
            "Dampness": sorted((PILOT / "dampness").glob("*.jpg"), key=lambda p: p.name.lower())[0],
            "Spalling": sorted((PILOT / "spalling").glob("*.jpg"), key=lambda p: p.name.lower())[0],
            "Vegetation": sorted((PILOT / "vegetation").glob("*.jpg"), key=lambda p: p.name.lower())[0],
        }
        for source_class, path in selected.items():
            response = client.post("/api/predict", data={"image": (image_bytes(path), path.name), "segmentation": "false"}, content_type="multipart/form-data")
            payload = response.get_json()
            data = payload.get("data", {}) if payload else {}
            detections = data.get("detections", [])
            supported = [d for d in detections if d.get("mapped_class_name")]
            measurement_ok = all({"box_width_pixels", "box_height_pixels", "box_area_pixels", "affected_area_percent"} <= set(d.get("measurement", {})) for d in supported)
            native_ok = all(d.get("native_class_name") and d.get("model_source") for d in detections)
            masks_ok = any(d.get("segmentation_available") and d.get("measurement", {}).get("mask_area_pixels") is not None for d in detections)
            recommendation_ok = all(d.get("recommendation") for d in supported)
            cases.append({"case": f"API upload {source_class}", "status": "PASS" if response.status_code == 201 and measurement_ok and native_ok and recommendation_ok else "FAIL", "http_status": response.status_code, "source_image": str(path.relative_to(ROOT)), "detections": len(detections), "supported_detections": len(supported), "masks_present": masks_ok, "measurement_fields_present": measurement_ok, "native_labels_and_sources_present": native_ok, "recommendations_present": recommendation_ok, "preliminary_severity": data.get("preliminary_severity"), "class_status": data.get("class_status"), "inspection_id": data.get("inspection_id")})

        invalid = client.post("/api/predict", data={"image": (io.BytesIO(b"not an image"), "bad.txt")}, content_type="multipart/form-data")
        cases.append({"case": "Invalid/unsupported upload", "status": "PASS" if invalid.status_code == 400 and invalid.get_json().get("error", {}).get("code") == "invalid_image" else "FAIL", "http_status": invalid.status_code, "response": invalid.get_json()})
        missing = client.post("/api/predict")
        cases.append({"case": "Missing image API error", "status": "PASS" if missing.status_code == 400 else "FAIL", "http_status": missing.status_code, "response": missing.get_json()})

        history = client.get("/api/history")
        history_data = history.get_json().get("data", [])
        cases.append({"case": "Inspection history/database", "status": "PASS" if history.status_code == 200 and len(history_data) == 5 and all("detections" in row for row in history_data) else "FAIL", "http_status": history.status_code, "records": len(history_data)})

        first_id = cases[0].get("inspection_id")
        pdf_case = {"case": "PDF generation/content", "status": "FAIL"}
        if first_id:
            pdf_response = client.post(f"/api/report/{first_id}")
            report_data = pdf_response.get_json().get("data", {})
            pdf_path = Path(ValidationConfig.REPORT_DIR) / report_data.get("report_filename", "")
            if pdf_response.status_code == 201 and pdf_path.exists():
                text = "\n".join(page.extract_text() or "" for page in PdfReader(str(pdf_path)).pages)
                required = ["Preliminary severity", "Pixel measurements", "Severity basis", "not millimetres"]
                pdf_case = {"case": "PDF generation/content", "status": "PASS" if all(item in text for item in required) else "FAIL", "http_status": pdf_response.status_code, "pages": len(PdfReader(str(pdf_path)).pages), "required_content_present": {item: item in text for item in required}}
        cases.append(pdf_case)

    report = {
        "status": "COMPLETED",
        "scope": "API-backed end-to-end validation using existing five-class pilot images and real local checkpoints",
        "models_and_data_unchanged": True,
        "browser_ui_validation": {"status": "BLOCKED", "reason": "Windows browser automation bridge could not determine the current Chrome URL safely; no React upload or console-error claim is made."},
        "pilot_reference": str((ROOT / "backend" / "reports" / "integrated_specialist_pilot" / "comparison_report.json").relative_to(ROOT)),
        "cases": cases,
        "summary": {"passed": sum(case["status"] == "PASS" for case in cases), "failed": sum(case["status"] == "FAIL" for case in cases), "blocked": 1},
        "remaining_bugs_or_gaps": ["React browser upload and browser console inspection remain unverified because the computer-use browser bridge was unavailable.", "No engineering-grade structural safety or accuracy claim is made."],
        "screenshots": [str(path.relative_to(ROOT)) for path in screenshots.iterdir()],
    }
    (OUT / "end_to_end_test_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(OUT / "end_to_end_test_report.json"), "summary": report["summary"], "cases": cases}, indent=2))


if __name__ == "__main__":
    main()
