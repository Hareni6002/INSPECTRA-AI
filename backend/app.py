"""INSPECTRA AI Flask application factory and entry point."""

from pathlib import Path
import logging

from flask import Flask, jsonify
from flask_cors import CORS
from werkzeug.exceptions import HTTPException


# ============================================================
# IMPORTS
# ============================================================

try:
    from .config import Config, missing_required_model_files
    from .database import init_db

    from .routes.history_routes import history_bp
    from .routes.prediction_routes import prediction_bp
    from .routes.report_routes import report_bp
    from .routes.building_routes import building_bp
    from .routes.intelligence_routes import intelligence_bp

    from .services.prediction_service import (
        ModelLoadError,
        PredictionService
    )
    from .services.detection_service import DetectionService

except ImportError:

    # Direct python app.py compatibility

    from config import Config, missing_required_model_files
    from database import init_db

    from routes.history_routes import history_bp
    from routes.prediction_routes import prediction_bp
    from routes.report_routes import report_bp
    from routes.building_routes import building_bp
    from routes.intelligence_routes import intelligence_bp

    from services.prediction_service import (
        ModelLoadError,
        PredictionService
    )
    from services.detection_service import DetectionService


# ============================================================
# APPLICATION FACTORY
# ============================================================

def create_app(config_object=Config, prediction_service=None):

    app = Flask(__name__)

    app.config.from_object(config_object)

    app.config["MAX_CONTENT_LENGTH"] = (
        app.config["MAX_CONTENT_LENGTH"]
    )

    # --------------------------------------------------------
    # CREATE REQUIRED DIRECTORIES
    # --------------------------------------------------------

    for directory in (
        app.config["UPLOAD_DIR"],
        app.config["REPORT_DIR"],
        app.config["DATABASE_DIR"]
    ):

        Path(directory).mkdir(
            parents=True,
            exist_ok=True
        )

    # --------------------------------------------------------
    # LOGGING
    # --------------------------------------------------------

    logging.basicConfig(
        level=getattr(
            logging,
            app.config["LOG_LEVEL"],
            logging.INFO
        )
    )

    # --------------------------------------------------------
    # CORS
    # --------------------------------------------------------

    CORS(
        app,
        resources={
            r"/api/*": {
                "origins": app.config["CORS_ORIGINS"]
            }
        }
    )

    # --------------------------------------------------------
    # DATABASE INITIALIZATION
    # --------------------------------------------------------

    init_db(
        app.config["DATABASE_PATH"]
    )

    # --------------------------------------------------------
    # CLASSIFICATION MODEL
    # --------------------------------------------------------

    if prediction_service is None:

        missing_models = missing_required_model_files(app.config)
        if missing_models:
            details = "\n".join(f"  - {name}: {path}" for name, path in missing_models.items())
            raise ModelLoadError(
                "Required model files are missing. Copy the checkpoints to the "
                f"documented destinations or set the matching INSPECTRA_*_MODEL_PATH environment variable:\n{details}"
            )

        try:

            prediction_service = PredictionService(
                app.config["MODEL_PATH"]
            )

        except ModelLoadError:

            app.logger.exception(
                "Unable to load classification model"
            )

            raise

    app.extensions["prediction_service"] = (
        prediction_service
    )
    app.extensions["detection_service"] = DetectionService(
        app.config.get("DETECTOR_MODEL_PATH", ""),
        app.config.get("DETECTOR_CONFIDENCE", 0.30),
        app.config.get("GROUNDING_DINO_CHECKPOINT", ""),
        app.config.get("GROUNDING_DINO_CONFIG", ""),
        app.config.get("SAM_CHECKPOINT", ""),
        app.config.get("DETECTOR_TEXT_THRESHOLD", 0.25),
        app.config.get("DETECTOR_MAX_AREA_RATIO", 0.65),
        app.config.get("DETECTOR_MAX_IMAGE_SIDE", 768),
        app.config.get("DETECTOR_ENABLE_SAM", True),
        model_paths=app.config.get("SPECIALIST_MODEL_PATHS", {}),
        enable_grounding_dino=app.config.get("ENABLE_GROUNDING_DINO", False),
    )

    # ========================================================
    # REGISTER BLUEPRINTS
    # ========================================================

    app.register_blueprint(
        prediction_bp,
        url_prefix="/api"
    )

    app.register_blueprint(
        history_bp,
        url_prefix="/api"
    )

    app.register_blueprint(
        report_bp,
        url_prefix="/api"
    )

    app.register_blueprint(
        building_bp,
        url_prefix="/api"
    )
    app.register_blueprint(intelligence_bp, url_prefix="/api")

    # ========================================================
    # HOME ROUTE
    # ========================================================

    @app.get("/")
    def home():

        return jsonify({

            "status": "success",

            "message": "INSPECTRA AI Backend Running"

        })

    # ========================================================
    # FILE SIZE ERROR HANDLER
    # ========================================================

    @app.errorhandler(413)
    def too_large(_error):

        return jsonify({

            "status": "error",

            "error": {

                "code": "file_too_large",

                "message": (
                    "Uploaded file exceeds the size limit."
                )

            }

        }), 413

    # ========================================================
    # GENERAL ERROR HANDLER
    # ========================================================

    @app.errorhandler(Exception)
    def unhandled(error):

        if isinstance(error, HTTPException):

            return jsonify({

                "status": "error",

                "error": {

                    "code": error.name.lower().replace(" ", "_"),

                    "message": error.description

                }

            }), error.code

        app.logger.exception(
            "Unhandled API error: %s",
            error
        )

        return jsonify({

            "status": "error",

            "error": {

                "code": "internal_error",

                "message": (
                    "An internal server error occurred."
                )

            }

        }), 500

    return app


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

app = None


if __name__ == "__main__":

    app = create_app()

    app.run(

        host=app.config["HOST"],

        port=app.config["PORT"],

        debug=False

    )
