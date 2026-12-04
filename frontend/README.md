# INSPECTRA AI frontend

Professional React/Vite dashboard for the existing INSPECTRA AI Flask backend. The frontend does not use dummy predictions or fabricated statistics: dashboard values are computed from the live `/api/history` response, and analysis results come from `/api/predict`.

## Requirements

- Node.js 18 or newer
- The Flask backend running at `http://127.0.0.1:5000`

## Setup and run on Windows PowerShell

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

For a production build:

```powershell
npm run build
npm run preview
```

During Vite development, `/api` is proxied to `http://127.0.0.1:5000/api`, avoiding browser CORS differences between `localhost` and `127.0.0.1`. To use a separately hosted backend:

```powershell
$env:VITE_API_BASE_URL = "http://127.0.0.1:5000/api"
npm run dev
```

## Backend integration

- `GET /api/health` and `GET /api/model-info` provide connection/model state.
- `POST /api/predict` sends the selected file using the required multipart field `image`.
- `GET /api/history` populates dashboard statistics and history.
- `GET /api/history/<inspection_id>` supports selecting inspection details.
- `POST /api/report/<inspection_id>` creates a report, then the returned download URL is opened.
- `GET /api/report/download/<filename>` downloads the generated PDF.

The New Inspection screen also supports browser camera capture through `MediaDevices.getUserMedia()`. It requests the environment/rear camera where supported, allows camera switching, captures a still JPEG, and submits that still through the same `/api/predict` endpoint. Camera access works on `localhost`; deployed applications must use HTTPS. If permission is denied or no camera exists, use the upload tab.

Inspection history supports search, defect/severity filters, date sorting, detail selection, and confirmed deletion through the existing `DELETE /api/history/<inspection_id>` endpoint.

The backend does not expose uploaded image files for history records, so the frontend shows the local preview during a new inspection and does not invent historical image URLs.
