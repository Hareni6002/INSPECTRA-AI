from datetime import datetime, timezone

from flask import Blueprint, current_app, jsonify, request

try:
    from ..database import connection
except ImportError:
    from database import connection


building_bp = Blueprint("buildings", __name__)


def _serialize(row):
    return {
        "building_id": row["building_id"],
        "name": row["name"],
        "created_at": row["created_at"],
        "inspection_count": row["inspection_count"],
        "last_inspection_date": row["last_inspection_date"],
    }


@building_bp.get("/buildings")
def list_buildings():
    with connection(current_app.config["DATABASE_PATH"]) as db:
        rows = db.execute(
            """SELECT b.building_id, b.name, b.created_at,
                      COUNT(i.inspection_id) AS inspection_count,
                      MAX(i.inspection_timestamp) AS last_inspection_date
                 FROM buildings b
                 LEFT JOIN inspections i ON i.building_id = b.building_id
                GROUP BY b.building_id
                ORDER BY b.name COLLATE NOCASE"""
        ).fetchall()
    return jsonify({"status": "success", "data": [_serialize(row) for row in rows]})


@building_bp.post("/buildings")
def create_building():
    payload = request.get_json(silent=True) or {}
    name = " ".join(str(payload.get("name", "")).split())
    if not name:
        return jsonify({"status": "error", "error": {"code": "invalid_building_name", "message": "Building name is required."}}), 400
    if len(name) > 120:
        return jsonify({"status": "error", "error": {"code": "invalid_building_name", "message": "Building name must be 120 characters or fewer."}}), 400
    timestamp = datetime.now(timezone.utc).isoformat()
    try:
        with connection(current_app.config["DATABASE_PATH"]) as db:
            cursor = db.execute("INSERT INTO buildings (name, created_at) VALUES (?, ?)", (name, timestamp))
            row = db.execute(
                "SELECT building_id, name, created_at, 0 AS inspection_count, NULL AS last_inspection_date FROM buildings WHERE building_id = ?",
                (cursor.lastrowid,),
            ).fetchone()
    except Exception as exc:
        if "UNIQUE constraint failed" in str(exc):
            return jsonify({"status": "error", "error": {"code": "duplicate_building", "message": "A building with this name already exists."}}), 409
        raise
    return jsonify({"status": "success", "data": _serialize(row)}), 201


@building_bp.delete("/buildings/<int:building_id>")
def delete_building(building_id):
    with connection(current_app.config["DATABASE_PATH"]) as db:
        building = db.execute("SELECT building_id, name FROM buildings WHERE building_id = ?", (building_id,)).fetchone()
        if building is None:
            return jsonify({"status": "error", "error": {"code": "not_found", "message": "Building not found."}}), 404
        detached = db.execute("SELECT COUNT(*) AS count FROM inspections WHERE building_id = ?", (building_id,)).fetchone()["count"]
        # Preserve inspection rows and reports. Removed building context becomes
        # an intentionally visible legacy record instead of being cascaded away.
        db.execute("UPDATE inspections SET building_id = NULL, floor_identifier = NULL WHERE building_id = ?", (building_id,))
        db.execute("DELETE FROM buildings WHERE building_id = ?", (building_id,))
    return jsonify({"status": "success", "data": {"building_id": building_id, "deleted": True, "detached_inspection_count": detached}})
