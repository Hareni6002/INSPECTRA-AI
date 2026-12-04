import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from flask import Blueprint, current_app, jsonify, request, send_from_directory
from werkzeug.utils import secure_filename
from PIL import Image

try:
    from ..database import connection
    from ..services.severity_service import assess_detection_results, assess_severity
    from ..utils.validators import validate_image
except ImportError:
    from database import connection
    from services.severity_service import assess_detection_results, assess_severity
    from utils.validators import validate_image

prediction_bp = Blueprint("prediction", __name__)


def error(message, code="bad_request", status=400):
    return jsonify({"status": "error", "error": {"code": code, "message": message}}), status


def inspection_context():
    raw_building_id = request.form.get("building_id", "").strip()
    floor_identifier = " ".join(request.form.get("floor_identifier", "").split())
    if not raw_building_id and not floor_identifier:
        return None, None, None
    if not raw_building_id or not floor_identifier:
        return None, None, error("Building and floor are both required for a new inspection.", "invalid_inspection_context")
    try:
        building_id = int(raw_building_id)
    except ValueError:
        return None, None, error("The selected building is invalid.", "invalid_inspection_context")
    with connection(current_app.config["DATABASE_PATH"]) as db:
        exists = db.execute("SELECT 1 FROM buildings WHERE building_id = ?", (building_id,)).fetchone()
    if exists is None:
        return None, None, error("The selected building no longer exists.", "invalid_inspection_context", 404)
    if len(floor_identifier) > 80:
        return None, None, error("Floor name must be 80 characters or fewer.", "invalid_inspection_context")
    return building_id, floor_identifier, None


@prediction_bp.get("/health")
def health():
    return jsonify({"status": "success", "data": {"service": "healthy", "model_loaded": True}})


@prediction_bp.get("/model-info")
def model_info():
    data = current_app.extensions["prediction_service"].model_info()
    data["detector"] = current_app.extensions["detection_service"].model_info()
    return jsonify({"status": "success", "data": data})


@prediction_bp.get("/uploads/<path:filename>")
def upload_asset(filename):
    return send_from_directory(current_app.config["UPLOAD_DIR"], filename)


@prediction_bp.post("/predict")
def predict():
    building_id, floor_identifier, context_error = inspection_context()
    if context_error:
        return context_error
    file = request.files.get("image")
    segmentation_option = request.form.get("segmentation", request.args.get("segmentation"))
    enable_sam = None if segmentation_option is None else str(segmentation_option).strip().lower() not in {"0", "false", "no", "off"}
    try:
        extension = validate_image(file, current_app.config)
    except ValueError as exc:
        return error(str(exc), "invalid_image")
    inspection_id = uuid.uuid4().hex
    filename = f"{inspection_id}.{extension}"
    path = Path(current_app.config["UPLOAD_DIR"]) / secure_filename(filename)
    try:
        file.save(path)
        result = current_app.extensions["prediction_service"].predict(str(path))
        annotated_filename = f"{inspection_id}_annotated.jpg"
        try:
            detection = current_app.extensions["detection_service"].predict(
                str(path), str(Path(current_app.config["UPLOAD_DIR"]) / annotated_filename), enable_sam=enable_sam
            )
        except RuntimeError as exc:
            current_app.logger.exception("Object detection failed; preserving classification result")
            detection = {
                "status": "error",
                "message": str(exc),
                "detections": [],
                "candidate_detections": [],
                "rejected_detections": [],
                "annotated_image_filename": None,
            }
        if not detection["annotated_image_filename"]:
            annotated_filename = None
            (Path(current_app.config["UPLOAD_DIR"]) / f"{inspection_id}_annotated.jpg").unlink(missing_ok=True)
        timestamp = datetime.now(timezone.utc).isoformat()
        with Image.open(path) as uploaded_image:
            image_width, image_height = uploaded_image.size
        severity_result = assess_detection_results(detection["detections"], image_width, image_height, result["defect"])
        detection["detections"] = severity_result["detections"]
        candidate_detections = detection.get("candidate_detections", detection["detections"])
        rejected_detections = detection.get("rejected_detections", [])
        severity = severity_result["overall_severity"]
        with connection(current_app.config["DATABASE_PATH"]) as db:
            db.execute("INSERT INTO inspections (inspection_id, image_filename, predicted_defect, confidence, top_predictions_json, preliminary_severity, inspection_timestamp, report_filename, detections_json, candidate_detections_json, detection_status, annotated_image_filename, building_id, floor_identifier) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?)", (inspection_id, filename, result["defect"], result["confidence"], json.dumps(result["top_predictions"]), severity, timestamp, json.dumps(detection["detections"]), json.dumps(candidate_detections), detection["status"], annotated_filename, building_id, floor_identifier))
        canonical_names = ("Corrosion", "Crack", "Dampness", "Spalling", "Vegetation")
        summary = [{"class_name": name, "count": sum(item.get("mapped_class_name") == name or (item.get("mapped_class_name") is None and item.get("class_name") == name) for item in detection["detections"])} for name in canonical_names if any(item.get("mapped_class_name") == name or (item.get("mapped_class_name") is None and item.get("class_name") == name) for item in detection["detections"])]
        class_status = {name: ("detected" if any(item.get("mapped_class_name") == name for item in detection["detections"]) else "not_detected") for name in canonical_names}
        return jsonify({"status": "success", "data": {"inspection_id": inspection_id, "image_filename": filename, "predicted_defect": result["defect"], "confidence": result["confidence"], "screening_score": result.get("screening_score", min(float(result["confidence"]), 95.0)), "top_predictions": result["top_predictions"], "preliminary_severity": severity, "severity_disclaimer": severity_result["disclaimer"], "inspection_timestamp": timestamp, "detections": detection["detections"], "candidate_detections": candidate_detections, "rejected_detections": rejected_detections, "detection_status": detection["status"], "detection_backend": detection.get("model_backend"), "detection_message": detection["message"], "detection_timings": detection.get("timings", {}), "filtered_counts": detection.get("filtered_counts", {}), "overlap_policy": detection.get("overlap_policy", "Predictions are retained as returned by the detector."), "segmentation_enabled": detection.get("segmentation_enabled", enable_sam is not False), "annotated_image_url": f"/api/uploads/{annotated_filename}" if annotated_filename else None, "defect_summary": summary, "class_status": class_status, "unsupported_classes": ["rebar_exposure", "crushing", "mold", "peeling_paint"], "building_id": building_id, "floor_identifier": floor_identifier, "severity_assessment": {key: value for key, value in severity_result.items() if key != "detections"}}}), 201
    except RuntimeError as exc:
        path.unlink(missing_ok=True)
        annotated_path = Path(current_app.config["UPLOAD_DIR"]) / f"{inspection_id}_annotated.jpg"
        annotated_path.unlink(missing_ok=True)
        message = str(exc)
        code = "detection_error" if "Object detection failed" in message else "inference_error"
        return error(message if code == "detection_error" else "Image classification failed", code, 500)
    except Exception:
        path.unlink(missing_ok=True)
        current_app.logger.exception("Prediction request failed")
        return error("Unable to process the inspection", "processing_error", 500)
