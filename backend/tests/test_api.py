import io
import sqlite3
from pathlib import Path

import pytest
from PIL import Image

from backend.app import create_app


class FakePredictionService:
    def model_info(self):
        return {"task": "classify", "classes": {"0": "Corrosion", "1": "Crack", "2": "Spalling", "3": "Vegetation", "4": "Dampness"}, "class_count": 5}

    def predict(self, _path):
        return {"defect": "Crack", "confidence": 96.5, "top_predictions": [{"defect": "Crack", "confidence": 96.5}, {"defect": "Spalling", "confidence": 2.0}, {"defect": "Dampness", "confidence": 1.5}]}


@pytest.fixture()
def client(tmp_path):
    class TestConfig:
        MODEL_PATH = "unused"
        UPLOAD_DIR = str(tmp_path / "uploads")
        REPORT_DIR = str(tmp_path / "reports")
        DATABASE_DIR = str(tmp_path / "database")
        DATABASE_PATH = str(tmp_path / "database" / "test.sqlite3")
        MAX_CONTENT_LENGTH = 10 * 1024 * 1024
        CORS_ORIGINS = ["http://localhost:3000"]
        ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
        ALLOWED_MIME_TYPES = {"image/jpeg", "image/png"}
        LOG_LEVEL = "INFO"
        HOST = "127.0.0.1"
        PORT = 5000
    return create_app(TestConfig, FakePredictionService()).test_client()


def image_bytes():
    output = io.BytesIO()
    Image.new("RGB", (20, 20), "white").save(output, format="PNG")
    output.seek(0)
    return output


def test_health_and_model_info(client):
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/model-info").get_json()["data"]["class_count"] == 5


def test_missing_and_invalid_upload(client):
    assert client.post("/api/predict").status_code == 400
    response = client.post("/api/predict", data={"image": (io.BytesIO(b"not image"), "bad.txt")}, content_type="multipart/form-data")
    assert response.status_code == 400


def test_prediction_history_and_report(client):
    response = client.post("/api/predict", data={"image": (image_bytes(), "wall.png")}, content_type="multipart/form-data")
    assert response.status_code == 201
    data = response.get_json()["data"]
    assert {"predicted_defect", "confidence", "top_predictions", "preliminary_severity"} <= data.keys()
    assert data["preliminary_severity"] == "Moderate"
    assert data["severity_assessment"]["calibration_status"] == "not_calibrated"
    assert "not millimetres" in data["severity_disclaimer"]
    inspection_id = data["inspection_id"]
    assert client.get("/api/history").status_code == 200
    assert client.get(f"/api/history/{inspection_id}").status_code == 200
    report = client.post(f"/api/report/{inspection_id}")
    assert report.status_code == 201
    filename = report.get_json()["data"]["report_filename"]
    assert client.get(f"/api/report/download/{filename}").status_code == 200
    assert client.delete(f"/api/history/{inspection_id}").status_code == 200


def test_building_floor_workflow_and_metadata_persistence(client):
    assert client.post("/api/buildings", json={"name": "North Block"}).status_code == 201
    duplicate = client.post("/api/buildings", json={"name": " north   block "})
    assert duplicate.status_code == 409
    building = client.get("/api/buildings").get_json()["data"][0]
    assert building["name"] == "North Block"

    response = client.post(
        "/api/predict",
        data={
            "image": (image_bytes(), "wall.png"),
            "building_id": str(building["building_id"]),
            "floor_identifier": "Floor 2",
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 201
    data = response.get_json()["data"]
    assert data["building_id"] == building["building_id"]
    assert data["floor_identifier"] == "Floor 2"

    history = client.get("/api/history?building_id=%s&floor=Floor%%202" % building["building_id"])
    assert history.status_code == 200
    assert history.get_json()["data"][0]["building_name"] == "North Block"
    assert history.get_json()["data"][0]["floor_identifier"] == "Floor 2"

    deleted = client.delete(f"/api/buildings/{building['building_id']}")
    assert deleted.status_code == 200
    assert deleted.get_json()["data"]["detached_inspection_count"] == 1
    assert client.get("/api/buildings").get_json()["data"] == []
    legacy = client.get("/api/history").get_json()["data"][-1]
    assert legacy["building_id"] is None
    assert legacy["floor_identifier"] is None
