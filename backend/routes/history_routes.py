import json
from pathlib import Path
from flask import Blueprint, current_app, jsonify, request
try:
    from ..database import connection
except ImportError:
    from database import connection

history_bp = Blueprint("history", __name__)


def serialize(row):
    item = dict(row)
    item["top_predictions"] = json.loads(item.pop("top_predictions_json"))
    item["detections"] = json.loads(item.pop("detections_json", "[]") or "[]")
    item["candidate_detections"] = json.loads(item.pop("candidate_detections_json", "[]") or "[]")
    return item


@history_bp.get("/history")
def history():
    building_id = request.args.get("building_id", type=int)
    floor_identifier = request.args.get("floor", type=str)
    clauses = []
    values = []
    if building_id is not None:
        clauses.append("i.building_id = ?")
        values.append(building_id)
    if floor_identifier:
        clauses.append("i.floor_identifier = ?")
        values.append(floor_identifier.strip())
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    with connection(current_app.config["DATABASE_PATH"]) as db:
        rows = db.execute(f"SELECT i.*, b.name AS building_name FROM inspections i LEFT JOIN buildings b ON b.building_id = i.building_id{where} ORDER BY i.inspection_timestamp DESC", values).fetchall()
    return jsonify({"status": "success", "data": [serialize(row) for row in rows]})


@history_bp.get("/history/<inspection_id>")
def detail(inspection_id):
    with connection(current_app.config["DATABASE_PATH"]) as db:
        row = db.execute("SELECT * FROM inspections WHERE inspection_id = ?", (inspection_id,)).fetchone()
    if row is None:
        return jsonify({"status": "error", "error": {"code": "not_found", "message": "Inspection not found"}}), 404
    return jsonify({"status": "success", "data": serialize(row)})


@history_bp.delete("/history/<inspection_id>")
def delete(inspection_id):
    with connection(current_app.config["DATABASE_PATH"]) as db:
        row = db.execute("SELECT image_filename, report_filename, annotated_image_filename FROM inspections WHERE inspection_id = ?", (inspection_id,)).fetchone()
        if row is None:
            return jsonify({"status": "error", "error": {"code": "not_found", "message": "Inspection not found"}}), 404
        db.execute("DELETE FROM inspections WHERE inspection_id = ?", (inspection_id,))
    for folder, filename in ((current_app.config["UPLOAD_DIR"], row["image_filename"]), (current_app.config["UPLOAD_DIR"], row["annotated_image_filename"]), (current_app.config["REPORT_DIR"], row["report_filename"])):
        if filename:
            target = (Path(folder) / filename).resolve()
            if target.parent == Path(folder).resolve() and target.is_file():
                target.unlink()
    return jsonify({"status": "success", "data": {"inspection_id": inspection_id, "deleted": True}})
