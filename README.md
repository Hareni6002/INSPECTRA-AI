# INSPECTRA AI

AI-based building defect classification, specialist detection, and preliminary
severity assessment. The application uses the existing YOLO11 classification
model plus the existing specialist detector checkpoints; it does not retrain
or modify any model.

## Windows setup

Use PowerShell from the repository root (`D:\INSPECTRA_AI` or the folder where
the project was copied).

### Python environment and backend

Install Python 3.10+ and create an isolated environment:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
```

Copy the required model files into the destinations in [MODEL_SETUP.md](MODEL_SETUP.md).
The backend resolves those paths from the project root. If a checkpoint is
stored elsewhere, set its documented `INSPECTRA_*_MODEL_PATH` environment
variable to an absolute path or a path relative to the project root.

Start the API:

```powershell
python -m backend.app
```

The API listens at `http://127.0.0.1:5000`. Startup stops with a clear list of
missing required checkpoints. Grounding DINO and SAM remain optional and are
disabled by default.

### Frontend

Install Node.js 18+ and install the frontend dependencies:

```powershell
cd frontend
npm install
```

In a second PowerShell window, start the Vite development server:

```powershell
cd D:\INSPECTRA_AI\frontend
npm run dev
```

Open the URL printed by Vite, normally `http://localhost:5173`.

For a production build:

```powershell
cd frontend
npm run build
```

### Tests

From the project root with the virtual environment active:

```powershell
python -m pytest backend\tests -q
```

The tests use a fake prediction service where appropriate and do not retrain,
overwrite, or delete model files.

## Configuration

The backend accepts environment variables for model locations and runtime
directories. The most relevant model variables are `INSPECTRA_MODEL_PATH`,
`INSPECTRA_GROUP4_MODEL_PATH`, `INSPECTRA_TEAM1_MODEL_PATH`, and
`INSPECTRA_VEGETATION_MODEL_PATH`. See [MODEL_SETUP.md](MODEL_SETUP.md) for the
complete model inventory and exact destinations.
