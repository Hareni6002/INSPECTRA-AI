# INSPECTRA AI model setup

This file is for moving the existing project to another Windows laptop. Copy
the existing checkpoint files; do not retrain, rename, overwrite, or replace
them with newly downloaded weights unless that is an intentional model change.

## Checkpoint inventory

The normal application startup/prediction path uses these existing models:

| Role | Model identity | Required destination relative to project root | Environment override |
|---|---|---|---|
| Classification | Existing Ultralytics YOLO11 image-classification model (`best.pt`) | `backend\models\best.pt` | `INSPECTRA_MODEL_PATH` |
| Specialist detection | Existing Group 4 YOLO26n RC damage segmenter (`model.pt`) | `backend\reports\hf_building_defect_models\models\group4_rc_damage_segmenter\model.pt` | `INSPECTRA_GROUP4_MODEL_PATH` |
| Specialist detection | Existing Team 1 YOLO26n building-defect detector (`model.pt`) | `backend\reports\hf_building_defect_models\models\team1_building_defect_detector\model.pt` | `INSPECTRA_TEAM1_MODEL_PATH` |
| Specialist detection | Existing local wall-vegetation YOLO11n detector (`best.pt`) | `backend\runs\vegetation_experiment_01\weights\best.pt` | `INSPECTRA_VEGETATION_MODEL_PATH` |

The classification checkpoint is loaded by `PredictionService` during app
creation. The three specialist checkpoints are passed to `DetectionService`,
which attempts to load each as an Ultralytics detect/segment model during app
creation. Their existing class mappings and confidence behavior are unchanged.

## Optional weights

Grounding DINO and SAM are not needed for the normal application path and are
disabled by default. If an operator explicitly enables them, place the existing
weights at:

| Optional model | Destination | Environment variable |
|---|---|---|
| Grounding DINO SwinT OGC checkpoint | `backend\models\grounding_dino\groundingdino_swint_ogc.pth` | `INSPECTRA_GROUNDING_DINO_CHECKPOINT` |
| SAM ViT-B checkpoint | `backend\models\sam\sam_vit_b_01ec64.pth` | `INSPECTRA_SAM_CHECKPOINT` |

Enable only when the corresponding dependencies and valid checkpoints are
available:

```powershell
$env:INSPECTRA_ENABLE_GROUNDING_DINO = "true"
$env:INSPECTRA_DETECTOR_ENABLE_SAM = "true"
```

Both variables default to false. Grounding DINO also discovers its packaged
configuration automatically unless `INSPECTRA_GROUNDING_DINO_CONFIG` is set.

## Transfer procedure

1. Copy the entire project folder to the second laptop, excluding `.venv`,
   `frontend\node_modules`, and generated runtime files if desired.
2. Copy the four required checkpoint files into the exact destinations above.
3. Confirm the files exist:

   ```powershell
   Test-Path backend\models\best.pt
   Test-Path backend\reports\hf_building_defect_models\models\group4_rc_damage_segmenter\model.pt
   Test-Path backend\reports\hf_building_defect_models\models\team1_building_defect_detector\model.pt
   Test-Path backend\runs\vegetation_experiment_01\weights\best.pt
   ```

4. Follow the Python and frontend installation instructions in `README.md`.
5. Start the backend. If a required file is missing, startup reports the role
   and resolved path. Copy the file there or set its environment override.

Relative environment paths are interpreted from the project root. Absolute
Windows paths such as `D:\AI\weights\best.pt` are also supported. The legacy
`backend\...` locations remain the default fallback locations.
