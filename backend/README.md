# INSPECTRA AI backend

This is a modular Flask API for the supplied `models/best.pt` Ultralytics YOLO11 **image-classification** model. It reads class names from the model at startup and never treats the model as an object detector: it returns class probabilities, not bounding boxes or masks.

## Setup and run

From the repository root on Windows PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r backend\requirements.txt
py -m backend.app
```

The server listens on `http://127.0.0.1:5000`. The model is loaded once when the Flask application is created. `best.pt` is preserved in `backend/models/`.

## API

All responses use `{"status": "success", "data": ...}` or `{"status": "error", "error": {"code": ..., "message": ...}}`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Service/model health |
| GET | `/api/model-info` | Task and model class metadata |
| POST | `/api/predict` | Multipart upload with field `image`; JPG/JPEG/PNG |
| GET | `/api/history` | List saved inspections |
| GET | `/api/history/<inspection_id>` | Get one inspection |
| DELETE | `/api/history/<inspection_id>` | Delete inspection and owned files |
| POST | `/api/report/<inspection_id>` | Generate a PDF report |
| GET | `/api/report/download/<filename>` | Download a generated PDF |

Example:

```powershell
curl.exe -X POST http://127.0.0.1:5000/api/predict -F "image=@C:\path\to\building.jpg"
curl.exe -X POST http://127.0.0.1:5000/api/report/INSPECTION_ID -o report-response.json
```

## Configuration

Environment variables include `INSPECTRA_CORS_ORIGINS` (comma-separated frontend origins), `INSPECTRA_MAX_UPLOAD_BYTES` (default 10 MB), `INSPECTRA_MODEL_PATH`, `INSPECTRA_UPLOAD_DIR`, `INSPECTRA_REPORT_DIR`, `INSPECTRA_DATABASE_PATH`, `INSPECTRA_HOST`, `INSPECTRA_PORT`, and `INSPECTRA_SEVERITY_RULES` (for example `crack:high,vegetation:low`).

Severity is a configurable, preliminary screening label based on the predicted defect category. It is not derived from confidence alone and does not certify safety, remaining building life, or engineering compliance. A qualified civil/structural engineer must review the site.

## Tests

```powershell
py -m pytest backend\tests -q
```

The tests inject a fake prediction service so they do not retrain or run the supplied model. They cover health, model metadata, upload validation, prediction response structure, history, and PDF generation/download.

## Common errors

- `ultralytics is not installed`: activate the virtual environment and install `backend/requirements.txt`.
- `Model file not found`: verify `backend/models/best.pt` exists or set `INSPECTRA_MODEL_PATH`.
- `413`: reduce the image size or increase `INSPECTRA_MAX_UPLOAD_BYTES`.
- Invalid image: ensure the file is a real JPG, JPEG, or PNG, not merely renamed.
