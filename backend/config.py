"""Environment-driven application configuration."""
from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent


def _origins(value):
    return [item.strip() for item in value.split(",") if item.strip()]


class Config:
    MODEL_PATH = os.getenv("INSPECTRA_MODEL_PATH", str(BASE_DIR / "models" / "best.pt"))
    DETECTOR_MODEL_PATH = os.getenv("INSPECTRA_DETECTOR_MODEL_PATH", "")
    SPECIALIST_MODEL_PATHS = {
        "group4_rc_damage_segmenter": os.getenv("INSPECTRA_GROUP4_MODEL_PATH", str(BASE_DIR / "reports" / "hf_building_defect_models" / "models" / "group4_rc_damage_segmenter" / "model.pt")),
        "team1_building_defect_detector": os.getenv("INSPECTRA_TEAM1_MODEL_PATH", str(BASE_DIR / "reports" / "hf_building_defect_models" / "models" / "team1_building_defect_detector" / "model.pt")),
        "vegetation_wall_detector": os.getenv("INSPECTRA_VEGETATION_MODEL_PATH", str(BASE_DIR / "runs" / "vegetation_experiment_01" / "weights" / "best.pt")),
    }
    ENABLE_GROUNDING_DINO = os.getenv("INSPECTRA_ENABLE_GROUNDING_DINO", "false").lower() not in {"0", "false", "no", "off"}
    DETECTOR_CONFIDENCE = float(os.getenv("INSPECTRA_DETECTOR_CONFIDENCE", "0.30"))
    DETECTOR_TEXT_THRESHOLD = float(os.getenv("INSPECTRA_DETECTOR_TEXT_THRESHOLD", "0.25"))
    DETECTOR_MAX_AREA_RATIO = float(os.getenv("INSPECTRA_DETECTOR_MAX_AREA_RATIO", "0.65"))
    DETECTOR_MAX_IMAGE_SIDE = int(os.getenv("INSPECTRA_DETECTOR_MAX_IMAGE_SIDE", "768"))
    DETECTOR_ENABLE_SAM = os.getenv("INSPECTRA_DETECTOR_ENABLE_SAM", "true").lower() not in {"0", "false", "no", "off"}
    GROUNDING_DINO_CHECKPOINT = os.getenv("INSPECTRA_GROUNDING_DINO_CHECKPOINT", str(BASE_DIR / "models" / "grounding_dino" / "groundingdino_swint_ogc.pth"))
    GROUNDING_DINO_CONFIG = os.getenv("INSPECTRA_GROUNDING_DINO_CONFIG", "")
    SAM_CHECKPOINT = os.getenv("INSPECTRA_SAM_CHECKPOINT", str(BASE_DIR / "models" / "sam" / "sam_vit_b_01ec64.pth"))
    UPLOAD_DIR = os.getenv("INSPECTRA_UPLOAD_DIR", str(BASE_DIR / "uploads"))
    REPORT_DIR = os.getenv("INSPECTRA_REPORT_DIR", str(BASE_DIR / "reports"))
    DATABASE_DIR = os.getenv("INSPECTRA_DATABASE_DIR", str(BASE_DIR / "database"))
    DATABASE_PATH = os.getenv("INSPECTRA_DATABASE_PATH", str(Path(DATABASE_DIR) / "inspections.sqlite3"))
    MAX_CONTENT_LENGTH = int(os.getenv("INSPECTRA_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
    CORS_ORIGINS = _origins(os.getenv("INSPECTRA_CORS_ORIGINS", "http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000,http://127.0.0.1:5173"))
    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
    ALLOWED_MIME_TYPES = {"image/jpeg", "image/png"}
    LOG_LEVEL = os.getenv("INSPECTRA_LOG_LEVEL", "INFO").upper()
    HOST = os.getenv("INSPECTRA_HOST", "127.0.0.1")
    PORT = int(os.getenv("INSPECTRA_PORT", "5000"))
