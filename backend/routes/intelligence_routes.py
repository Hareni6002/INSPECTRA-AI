from datetime import datetime, timezone
from flask import Blueprint, current_app, jsonify, request

try:
    from ..database import connection
except ImportError:
    from database import connection

intelligence_bp = Blueprint("intelligence", __name__)

@intelligence_bp.get("/defects")
def defects():
    with connection(current_app.config["DATABASE_PATH"]) as db:
        rows = db.execute("SELECT * FROM tracked_defects ORDER BY updated_at DESC").fetchall()
    return jsonify({"status": "success", "data": [dict(row) for row in rows]})

@intelligence_bp.put("/defects/<defect_id>")
def update_defect(defect_id):
    payload = request.get_json(silent=True) or {}
    inspection_id = str(payload.get("inspection_id", "")).strip()
    status = str(payload.get("status", "Newly Detected")).strip()
    notes = str(payload.get("notes", "")).strip()
    allowed = {"Newly Detected", "Under Review", "Maintenance Required", "Repair in Progress", "Repaired", "Closed"}
    if not inspection_id or status not in allowed:
        return jsonify({"status": "error", "error": {"code": "invalid_defect", "message": "A valid inspection and status are required."}}), 400
    now = datetime.now(timezone.utc).isoformat()
    with connection(current_app.config["DATABASE_PATH"]) as db:
        exists = db.execute("SELECT 1 FROM inspections WHERE inspection_id = ?", (inspection_id,)).fetchone()
        if exists is None:
            return jsonify({"status": "error", "error": {"code": "not_found", "message": "Inspection not found."}}), 404
        db.execute("INSERT INTO tracked_defects (defect_id, inspection_id, status, notes, updated_at) VALUES (?, ?, ?, ?, ?) ON CONFLICT(inspection_id) DO UPDATE SET defect_id=excluded.defect_id, status=excluded.status, notes=excluded.notes, updated_at=excluded.updated_at", (defect_id, inspection_id, status, notes, now))
        row = db.execute("SELECT * FROM tracked_defects WHERE defect_id = ?", (defect_id,)).fetchone()
    return jsonify({"status": "success", "data": dict(row)})
