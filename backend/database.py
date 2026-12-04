"""Small SQLite persistence layer."""
import sqlite3
from contextlib import contextmanager
from pathlib import Path


def init_db(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS inspections (
            inspection_id TEXT PRIMARY KEY, image_filename TEXT NOT NULL,
            predicted_defect TEXT NOT NULL, confidence REAL NOT NULL,
            top_predictions_json TEXT NOT NULL, preliminary_severity TEXT NOT NULL,
            inspection_timestamp TEXT NOT NULL, report_filename TEXT,
            detections_json TEXT NOT NULL DEFAULT '[]',
            candidate_detections_json TEXT NOT NULL DEFAULT '[]',
            detection_status TEXT NOT NULL DEFAULT 'unavailable',
            annotated_image_filename TEXT
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS buildings (
            building_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL COLLATE NOCASE UNIQUE,
            created_at TEXT NOT NULL
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS tracked_defects (
            defect_id TEXT PRIMARY KEY,
            inspection_id TEXT NOT NULL UNIQUE,
            status TEXT NOT NULL DEFAULT 'Newly Detected',
            notes TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL
        )""")
        existing = {row[1] for row in db.execute("PRAGMA table_info(inspections)").fetchall()}
        if "detections_json" not in existing:
            db.execute("ALTER TABLE inspections ADD COLUMN detections_json TEXT NOT NULL DEFAULT '[]'")
        if "candidate_detections_json" not in existing:
            db.execute("ALTER TABLE inspections ADD COLUMN candidate_detections_json TEXT NOT NULL DEFAULT '[]'")
        if "detection_status" not in existing:
            db.execute("ALTER TABLE inspections ADD COLUMN detection_status TEXT NOT NULL DEFAULT 'unavailable'")
        if "annotated_image_filename" not in existing:
            db.execute("ALTER TABLE inspections ADD COLUMN annotated_image_filename TEXT")
        if "building_id" not in existing:
            db.execute("ALTER TABLE inspections ADD COLUMN building_id INTEGER")
        if "floor_identifier" not in existing:
            db.execute("ALTER TABLE inspections ADD COLUMN floor_identifier TEXT")
        db.execute("CREATE INDEX IF NOT EXISTS idx_inspections_building_floor ON inspections(building_id, floor_identifier)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_inspections_timestamp ON inspections(inspection_timestamp)")
        db.commit()


@contextmanager
def connection(path):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    try:
        yield db
        db.commit()
    finally:
        db.close()
