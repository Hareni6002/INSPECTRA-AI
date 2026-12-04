import json
import uuid
from pathlib import Path
from flask import Blueprint, current_app, jsonify, send_from_directory
try:
    from ..database import connection
    from ..services.report_service import generate_report
except ImportError:
    from database import connection
    from services.report_service import generate_report

report_bp = Blueprint("reports", __name__)


@report_bp.post("/report/<inspection_id>")
def create_report(inspection_id):
    with connection(current_app.config["DATABASE_PATH"]) as db:
        row = db.execute("SELECT * FROM inspections WHERE inspection_id = ?", (inspection_id,)).fetchone()
    if row is None:
        return jsonify({"status": "error", "error": {"code": "not_found", "message": "Inspection not found"}}), 404
    inspection = dict(row)
    inspection["detections"] = json.loads(inspection.pop("detections_json", "[]") or "[]")
    annotated = inspection.pop("annotated_image_filename", None)
    inspection["annotated_image_path"] = str(Path(current_app.config["UPLOAD_DIR"]) / annotated) if annotated else None
    filename = inspection["report_filename"] or f"inspection_{inspection_id}_{uuid.uuid4().hex[:8]}.pdf"
    path = Path(current_app.config["REPORT_DIR"]) / filename
    try:
        generate_report(str(path), inspection, str(Path(current_app.config["UPLOAD_DIR"]) / inspection["image_filename"]))
        with connection(current_app.config["DATABASE_PATH"]) as db:
            db.execute("UPDATE inspections SET report_filename = ? WHERE inspection_id = ?", (filename, inspection_id))
        return jsonify({"status": "success", "data": {"inspection_id": inspection_id, "report_filename": filename, "download_url": f"/api/report/download/{filename}"}}), 201
    except Exception:
        current_app.logger.exception("Report generation failed")
        return jsonify({"status": "error", "error": {"code": "report_error", "message": "Unable to generate report"}}), 500


@report_bp.get("/report/download/<filename>")
def download_report(filename):
    safe = Path(filename).name
    if safe != filename or not safe.lower().endswith(".pdf"):
        return jsonify({"status": "error", "error": {"code": "invalid_filename", "message": "Invalid report filename"}}), 400
    if not (Path(current_app.config["REPORT_DIR"]) / safe).is_file():
        return jsonify({"status": "error", "error": {"code": "not_found", "message": "Report not found"}}), 404
    return send_from_directory(current_app.config["REPORT_DIR"], safe, as_attachment=True, download_name=safe)
