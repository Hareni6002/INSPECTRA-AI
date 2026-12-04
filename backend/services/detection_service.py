"""Optional multi-defect detection using local Grounding DINO + SAM.

The classification model remains separate. This service never treats the
classification checkpoint as a detector and never fabricates boxes.
"""
from __future__ import annotations

from pathlib import Path
import copy
import hashlib
import os
import tempfile
import threading
import time

import cv2
import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

try:
    from groundingdino.util.inference import load_model, load_image, predict as dino_predict
except ImportError:  # pragma: no cover
    load_model = load_image = dino_predict = None

try:
    from segment_anything import SamPredictor, sam_model_registry
except ImportError:  # pragma: no cover
    SamPredictor = sam_model_registry = None

try:
    from .detection_validation import CLASS_RULES, validate_candidates
except ImportError:  # pragma: no cover
    from services.detection_validation import CLASS_RULES, validate_candidates

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover
    YOLO = None


CANONICAL_CLASSES = {
    "corrosion": (0, "Corrosion"), "crack": (1, "Crack"),
    "dampness": (2, "Dampness"), "spalling": (3, "Spalling"),
    "vegetation": (4, "Vegetation"),
}

PROMPTS = {
    "Corrosion": "visible corrosion, rust, oxidation, rust staining, or exposed rusty rebar on a building structure",
    "Crack": "visible crack, fracture, fissure, or structural concrete crack on a building surface",
    "Dampness": "visible damp patch, moisture stain, water seepage, water damage, or wet discoloration on a building surface",
    "Spalling": "visible spalled concrete, chipped concrete, delamination, broken concrete, exposed aggregate, or exposed rebar",
    "Vegetation": "visible vegetation, ivy, moss, weeds, roots, or climbing plant growth attached to a building surface",
}

SPECIALIST_MAPPINGS = {
    "team1_building_defect_detector": {
        "crack": "Crack", "stairstep_crack": "Crack", "water_seepage": "Dampness",
    },
    "group4_rc_damage_segmenter": {
        "rebar_corrosion": "Corrosion", "spalling": "Spalling",
    },
    "vegetation_wall_detector": {
        "vegetation": "Vegetation",
    },
}

SPECIALIST_SOURCES = {
    "team1_building_defect_detector": "Team 1 YOLO26n building-defect detector",
    "group4_rc_damage_segmenter": "Group 4 YOLO26n RC damage segmenter",
    "vegetation_wall_detector": "INSPECTRA local wall-vegetation YOLO11n detector",
}


class DetectionService:
    def __init__(self, model_path: str | None = None, confidence: float = 0.30,
                 dino_checkpoint: str | None = None, dino_config: str | None = None,
                 sam_checkpoint: str | None = None, text_threshold: float = 0.25,
                 max_area_ratio: float = 0.65, max_image_side: int = 768,
                 enable_sam: bool = True, mask_output_dir: str | None = None,
                 model_paths: dict[str, str] | None = None,
                 enable_grounding_dino: bool = False):
        self.model = None
        self.model_path = str(model_path or "")
        self.models: list[dict] = []
        self.model_paths = {str(k): str(v) for k, v in (model_paths or {}).items() if v}
        self.dino_checkpoint = str(dino_checkpoint or "")
        self.dino_config = str(dino_config or "")
        self.sam_checkpoint = str(sam_checkpoint or "")
        self.confidence = float(confidence)
        self.text_threshold = float(text_threshold)
        self.max_area_ratio = float(max_area_ratio)
        self.max_image_side = int(max_image_side)
        self.enable_sam = bool(enable_sam)
        self.mask_output_dir = str(mask_output_dir) if mask_output_dir else None
        self.names: dict[int, str] = {}
        self.detector = None
        self.predictor = None
        self.backend = "none"
        self.reason = "No object detector is configured."
        self._lock = threading.Lock()
        self._result_cache: dict[tuple, dict] = {}
        self._model_load_seconds = None
        self.enable_grounding_dino = bool(enable_grounding_dino)
        if self.enable_grounding_dino and self.dino_checkpoint and self.sam_checkpoint:
            self.backend = "grounding_dino_sam"
            self.reason = "Grounding DINO + SAM configured; models load lazily on first prediction."
        elif self.model_paths:
            self._load_yolo_models()
        elif self.model_path:
            self._load_yolo()

    def _load_yolo(self):
        self._load_yolo_models({"legacy_detector": self.model_path})

    def _load_yolo_models(self, paths: dict[str, str] | None = None):
        if YOLO is None:
            self.reason = "Ultralytics is not installed for object detection."
            return
        loaded = []
        failures = []
        for key, path in (paths or self.model_paths).items():
            if not Path(path).is_file():
                failures.append(f"{key}: checkpoint not found")
                continue
            try:
                candidate = YOLO(path)
                task = getattr(candidate, "task", None)
                if task not in {"detect", "segment"}:
                    failures.append(f"{key}: task {task!r} is not object detection")
                    continue
                loaded.append({
                    "key": key, "model": candidate, "path": path, "task": task,
                    "names": {int(k): str(v) for k, v in dict(candidate.names).items()},
                    "mapping": SPECIALIST_MAPPINGS.get(key, {}),
                    "source": SPECIALIST_SOURCES.get(key, key),
                    "confidence": 0.15 if key == "team1_building_defect_detector" else self.confidence,
                })
            except Exception as exc:
                failures.append(f"{key}: {exc}")
        self.models = loaded
        if loaded:
            self.model = loaded[0]["model"]
            self.names = loaded[0]["names"]
            self.backend = "ultralytics_multi" if len(loaded) > 1 else "ultralytics"
            self.reason = "Specialist Ultralytics detectors loaded; predictions are retained per model without cross-model merging."
            if failures:
                self.reason += " Partial load: " + "; ".join(failures)
        else:
            self.reason = "; ".join(failures) if failures else "No detector checkpoints loaded."

    @property
    def available(self) -> bool:
        return self.backend in {"grounding_dino_sam", "ultralytics", "ultralytics_multi"}

    def model_info(self) -> dict:
        return {"available": self.available, "backend": self.backend,
                "task": "detect+segment" if self.backend == "grounding_dino_sam" else "detect+segment",
                "model_file": self.model_path or None, "grounding_dino_checkpoint": self.dino_checkpoint or None,
                "sam_checkpoint": self.sam_checkpoint or None, "classes": {str(k): v[1] for k, v in CANONICAL_CLASSES.items()},
                "models": [{"id": item["key"], "source": item["source"], "task": item["task"],
                            "model_file": item["path"], "native_classes": item["names"],
                            "mapped_classes": item["mapping"], "confidence": item["confidence"]} for item in self.models],
                "validation_rules": [{"model_id": model_id, "native_class_name": native_name, **rule} for (model_id, native_name), rule in CLASS_RULES.items()],
                "grounding_dino_optional": True, "grounding_dino_enabled": self.enable_grounding_dino,
                "box_threshold": self.confidence, "text_threshold": self.text_threshold,
                "device_policy": "cuda when available, otherwise explicit cpu", "max_image_side": self.max_image_side,
                "sam_enabled_by_default": self.enable_sam, "model_load_seconds": self._model_load_seconds,
                "cache_entries": len(self._result_cache), "reason": self.reason}

    @staticmethod
    def _iou(a, b):
        x1, y1, x2, y2 = a; u1, v1, u2, v2 = b
        ix1, iy1, ix2, iy2 = max(x1, u1), max(y1, v1), min(x2, u2), min(y2, v2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = max(1.0, (x2-x1)*(y2-y1) + (u2-u1)*(v2-v1) - inter)
        return inter / union

    def _load_grounding_sam(self):
        if self.detector is not None:
            return
        if load_model is None or SamPredictor is None or torch is None:
            raise RuntimeError("Grounding DINO and SAM dependencies are not installed")
        if not Path(self.dino_checkpoint).is_file() or not Path(self.sam_checkpoint).is_file():
            raise RuntimeError("Grounding DINO or SAM checkpoint is missing")
        if not self.dino_config:
            import groundingdino
            self.dino_config = str(Path(groundingdino.__file__).parent / "config" / "GroundingDINO_SwinT_OGC.py")
        if not Path(self.dino_config).is_file():
            raise RuntimeError(f"Grounding DINO configuration not found: {self.dino_config}")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        started = time.perf_counter()
        try:
            from transformers import BertModel
            if not hasattr(BertModel, "get_extended_attention_mask"):
                def get_extended_attention_mask(self, attention_mask, input_shape, device=None):
                    x = attention_mask[:, None, None, :] if attention_mask.dim() == 2 else attention_mask[:, None, :, :]
                    x = x.to(dtype=torch.float32, device=device); return (1.0 - x) * torch.finfo(x.dtype).min
                def invert_attention_mask(self, mask):
                    x = mask[:, None, None, :].to(dtype=torch.float32); return (1.0 - x) * torch.finfo(x.dtype).min
                def get_head_mask(self, head_mask, num_hidden_layers): return [None] * num_hidden_layers if head_mask is None else head_mask
                BertModel.get_extended_attention_mask = get_extended_attention_mask
                BertModel.invert_attention_mask = invert_attention_mask
                BertModel.get_head_mask = get_head_mask
            self.detector = load_model(self.dino_config, self.dino_checkpoint, device=device).eval()
            sam = sam_model_registry["vit_b"](checkpoint=self.sam_checkpoint).to(device).eval()
            self.predictor = SamPredictor(sam)
            self.device = device
            self._model_load_seconds = round(time.perf_counter() - started, 3)
        except Exception as exc:
            self.detector = None
            raise RuntimeError(f"Grounding DINO + SAM model load failed: {exc}") from exc

    def _predict_grounding_sam(self, image_path: str, annotated_path: str | None, enable_sam: bool):
        original = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if original is None:
            raise RuntimeError("OpenCV could not decode the uploaded image")
        height, width = original.shape[:2]
        scale = min(1.0, self.max_image_side / max(height, width))
        if scale < 1.0:
            resized = cv2.resize(original, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
            fd, temp_path = tempfile.mkstemp(suffix=".jpg")
            os.close(fd)
            try:
                if not cv2.imwrite(temp_path, resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90]):
                    raise RuntimeError("OpenCV could not write the temporary resized image")
                return self._predict_grounding_sam_core(temp_path, annotated_path, original, scale, enable_sam, Path(image_path).stem)
            finally:
                Path(temp_path).unlink(missing_ok=True)
        return self._predict_grounding_sam_core(image_path, annotated_path, original, scale, enable_sam, Path(image_path).stem)

    def _predict_grounding_sam_core(self, image_path: str, annotated_path: str | None, original_bgr: np.ndarray, scale: float, enable_sam: bool, source_stem: str):
        with self._lock:
            self._load_grounding_sam()
            started_total = time.perf_counter()
            started_dino = time.perf_counter()
            source, image_tensor = load_image(image_path)
            height, width = source.shape[:2]
            original_height, original_width = original_bgr.shape[:2]
            self.predictor.set_image(source)
            rendered = original_bgr.copy() if annotated_path else None
            candidates = []
            filtered_invalid = 0
            for class_id, class_name in ((v[0], v[1]) for v in CANONICAL_CLASSES.values()):
                with torch.inference_mode():
                    boxes, logits, phrases = dino_predict(self.detector, image_tensor, PROMPTS[class_name], self.confidence, self.text_threshold, self.device)
                for index in range(len(boxes)):
                    score = float(logits[index].detach().cpu())
                    box = boxes[index].detach().cpu().numpy() * np.array([width, height, width, height], dtype=np.float32)
                    x1, y1, x2, y2 = float(box[0]-box[2]/2), float(box[1]-box[3]/2), float(box[0]+box[2]/2), float(box[1]+box[3]/2)
                    if not (np.isfinite([x1,y1,x2,y2]).all() and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                        filtered_invalid += 1
                        continue
                    candidates.append((score, class_id, class_name, [x1,y1,x2,y2], str(phrases[index])))
            dino_seconds = time.perf_counter() - started_dino
            candidates.sort(reverse=True, key=lambda item: item[0])
            kept=[]; filtered_oversized=filtered_duplicate=0
            sam_seconds = 0.0
            for score, class_id, class_name, box, phrase in candidates:
                if any(self._iou(box, old.get("_filter_box", old["box_xyxy"])) >= 0.70 for old in kept):
                    filtered_duplicate += 1; continue
                area_ratio=((box[2]-box[0])*(box[3]-box[1]))/(width*height)
                if area_ratio > self.max_area_ratio or (box[2]-box[0])/width > 0.95 or (box[3]-box[1])/height > 0.95:
                    filtered_oversized += 1; continue
                if not enable_sam:
                    mapped_box=[round(box[0]/width*original_width,2),round(box[1]/height*original_height,2),round(box[2]/width*original_width,2),round(box[3]/height*original_height,2)]
                    box_width=mapped_box[2]-mapped_box[0]; box_height=mapped_box[3]-mapped_box[1]
                    kept.append({"_filter_box":box,"class_id":class_id,"class_name":class_name,"confidence":round(score*100,2),"grounding_phrase":phrase,"box_xyxy":mapped_box,"box_normalized":[round((mapped_box[0]+mapped_box[2])/2/original_width,6),round((mapped_box[1]+mapped_box[3])/2/original_height,6),round(box_width/original_width,6),round(box_height/original_height,6)],"box_width_pixels":box_width,"box_height_pixels":box_height,"box_area_pixels":box_width*box_height,"segmentation_available":False,"verification_status":"UNVERIFIED"})
                    continue
                started_sam = time.perf_counter()
                with torch.inference_mode():
                    masks, sam_scores, _ = self.predictor.predict(box=np.array(box), multimask_output=False)
                sam_seconds += time.perf_counter() - started_sam
                mask=masks[0]; ys,xs=np.where(mask)
                if len(xs)==0: filtered_invalid += 1; continue
                mask_path = None
                mask_original = cv2.resize(mask.astype(np.uint8), (original_width, original_height), interpolation=cv2.INTER_NEAREST).astype(bool)
                if self.mask_output_dir:
                    mask_dir = Path(self.mask_output_dir); mask_dir.mkdir(parents=True, exist_ok=True)
                    mask_path_obj = mask_dir / f"{source_stem}__{len(kept)}__{class_name.lower()}.png"
                    cv2.imwrite(str(mask_path_obj), (mask_original.astype(np.uint8) * 255))
                    mask_path = str(mask_path_obj)
                if rendered is not None:
                    tint = np.zeros_like(rendered); tint[:, :] = (0, 210, 255)
                    rendered[mask_original] = cv2.addWeighted(rendered[mask_original], 0.55, tint[mask_original], 0.45, 0)
                mask_box=[int(xs.min()/width*original_width),int(ys.min()/height*original_height),int(xs.max()/width*original_width),int(ys.max()/height*original_height)]
                mask_area=int(cv2.resize(mask.astype(np.uint8), (original_width, original_height), interpolation=cv2.INTER_NEAREST).sum())
                contours,_=cv2.findContours((mask_original if rendered is not None else mask).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                polygon=[]
                if contours:
                    contour=max(contours,key=cv2.contourArea); epsilon=0.005*cv2.arcLength(contour,True); polygon=[[round(point[0]*original_width/(original_width if rendered is not None else width)),round(point[1]*original_height/(original_height if rendered is not None else height))] for point in cv2.approxPolyDP(contour,epsilon,True)[:100][:,0,:]]
                box_width=mask_box[2]-mask_box[0]; box_height=mask_box[3]-mask_box[1]
                kept.append({"_filter_box":box,"class_id":class_id,"class_name":class_name,"confidence":round(score*100,2),"sam_confidence":round(float(sam_scores[0])*100,2),"grounding_phrase":phrase,"box_xyxy": [round(v,2) for v in mask_box],"box_normalized":[round((mask_box[0]+mask_box[2])/2/original_width,6),round((mask_box[1]+mask_box[3])/2/original_height,6),round(box_width/original_width,6),round(box_height/original_height,6)],"box_width_pixels":box_width,"box_height_pixels":box_height,"box_area_pixels":box_width*box_height,"mask_area_pixels":mask_area,"mask_area_ratio":round(mask_area/(original_width*original_height),6),"mask_polygon":polygon,"mask_path":mask_path,"verification_status":"UNVERIFIED"})
            if annotated_path:
                for item in kept:
                    x1,y1,x2,y2=map(int,item["box_xyxy"]); cv2.rectangle(rendered,(x1,y1),(x2,y2),(0,200,255),3); cv2.putText(rendered,f"{item['class_name']} {item['confidence']:.1f}%",(x1,max(20,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,200,255),2)
                cv2.imwrite(annotated_path,rendered)
            for item in kept:
                item.pop("_filter_box", None)
            return {"status":"detected" if kept else "no_detections","message":"Grounding DINO proposals refined by SAM; outputs are preliminary and unverified." if enable_sam else "Grounding DINO detection-only output; segmentation was disabled.","detections":kept,"filtered_counts":{"invalid":filtered_invalid,"oversized":filtered_oversized,"duplicate":filtered_duplicate},"annotated_image_filename":Path(annotated_path).name if annotated_path and kept else None,"model_backend":"grounding_dino_sam","segmentation_enabled":enable_sam,"timings":{"dino_seconds":round(dino_seconds,3),"sam_seconds":round(sam_seconds,3),"total_seconds":round(time.perf_counter()-started_total,3),"model_load_seconds":self._model_load_seconds}}

    def predict(self, image_path: str, annotated_path: str | None = None, enable_sam: bool | None = None) -> dict:
        if not self.available:
            return {"status":"unavailable","message":self.reason,"detections":[],"annotated_image_filename":None}
        use_sam = self.enable_sam if enable_sam is None else bool(enable_sam)
        digest = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()
        cache_key = (digest, self.backend, self.confidence, self.text_threshold, self.max_area_ratio, self.max_image_side, use_sam)
        cached = self._result_cache.get(cache_key)
        if cached is not None:
            result = copy.deepcopy(cached["result"])
            result.setdefault("timings", {})["cache_hit"] = True
            if annotated_path and cached.get("annotated_bytes"):
                Path(annotated_path).write_bytes(cached["annotated_bytes"])
                result["annotated_image_filename"] = Path(annotated_path).name
            return result
        try:
            if self.backend == "grounding_dino_sam":
                result = self._predict_grounding_sam(image_path, annotated_path, use_sam)
            else:
                result = self._predict_yolo(image_path, annotated_path)
            result.setdefault("timings", {})["cache_hit"] = False
            annotated_bytes = Path(annotated_path).read_bytes() if annotated_path and Path(annotated_path).is_file() else None
            self._result_cache[cache_key] = {"result": copy.deepcopy(result), "annotated_bytes": annotated_bytes}
            return result
        except Exception as exc:
            raise RuntimeError(f"Object detection failed: {exc}") from exc

    def _predict_yolo(self, image_path, annotated_path):
        image = cv2.imread(image_path)
        if image is None:
            raise RuntimeError("OpenCV could not decode the uploaded image")
        height, width = image.shape[:2]
        candidates = []
        rendered = image.copy()
        timings = {"models": {}, "total_seconds": 0.0}
        overall_started = time.perf_counter()
        for item in self.models:
            started = time.perf_counter()
            result = item["model"].predict(source=image_path, conf=item["confidence"], verbose=False)[0]
            elapsed = time.perf_counter() - started
            timings["models"][item["key"]] = {
                "wall_seconds": round(elapsed, 4),
                "ultralytics_speed_ms": {k: round(float(v), 3) for k, v in (result.speed or {}).items()},
            }
            boxes = getattr(result, "boxes", None)
            masks = getattr(result, "masks", None)
            if boxes is None:
                continue
            for index, (coords, confidence, raw_id) in enumerate(zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist())):
                native_id = int(raw_id)
                native_name = item["names"].get(native_id, str(native_id))
                mapped_name = item["mapping"].get(native_name.strip().lower())
                x1, y1, x2, y2 = map(float, coords)
                x1, x2 = max(0, min(x1, width)), max(0, min(x2, width))
                y1, y2 = max(0, min(y1, height)), max(0, min(y2, height))
                if x2 <= x1 or y2 <= y1:
                    continue
                mask_polygon = None
                mask_area_ratio = None
                mask_available = bool(masks is not None and index < len(masks.xy))
                if mask_available:
                    polygon = np.asarray(masks.xy[index], dtype=np.float32)
                    mask_polygon = [[round(float(x), 2), round(float(y), 2)] for x, y in polygon[:200]]
                    mask_area_ratio = round(float(cv2.contourArea(polygon.astype(np.float32))) / (width * height), 6) if len(polygon) >= 3 else 0.0
                candidates.append({
                    "class_id": CANONICAL_CLASSES[mapped_name.lower()][0] if mapped_name else None,
                    "class_name": mapped_name or native_name,
                    "native_class_name": native_name,
                    "native_class_id": native_id,
                    "mapped_class_name": mapped_name,
                    "model_id": item["key"],
                    "model_source": item["source"],
                    "model_task": item["task"],
                    "confidence": round(float(confidence) * 100, 2),
                    "box_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    "box_normalized": [round((x1 + x2) / 2 / width, 6), round((y1 + y2) / 2 / height, 6), round((x2 - x1) / width, 6), round((y2 - y1) / height, 6)],
                    "box_width_pixels": round(x2 - x1, 2),
                    "box_height_pixels": round(y2 - y1, 2),
                    "segmentation_available": mask_available,
                    "segmentation": {"mask_polygon": mask_polygon, "mask_area_ratio": mask_area_ratio} if mask_available else None,
                    "verification_status": "UNVERIFIED",
                    "overlap_policy": "Retained independently; no cross-model NMS or silent merge.",
                })
        detections, rejected = validate_candidates(candidates, width, height)
        validated_candidates = detections + rejected
        for item in detections:
            x1, y1, x2, y2 = item["box_xyxy"]
            color = (0, 220, 255) if item.get("mapped_class_name") else (150, 150, 150)
            segmentation = item.get("segmentation") or {}
            polygon = segmentation.get("mask_polygon")
            if polygon and len(polygon) >= 3:
                cv2.fillPoly(rendered, [np.asarray(polygon, dtype=np.int32)], (0, 180, 220))
            cv2.rectangle(rendered, (int(x1), int(y1)), (int(x2), int(y2)), color, 3)
            label = f"{item.get('native_class_name', item.get('class_name'))} {float(item.get('confidence', 0)):.1f}%"
            cv2.putText(rendered, label, (int(x1), max(20, int(y1) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        timings["total_seconds"] = round(time.perf_counter() - overall_started, 4)
        if annotated_path and detections:
            cv2.imwrite(annotated_path, rendered)
        return {"status": "detected" if detections else ("uncertain" if rejected else "no_detections"),
                "message": "Accepted specialist boxes are rendered; rejected candidates remain separate for audit." if detections else ("Candidates require manual review and were not rendered." if rejected else "No specialist boxes were produced."),
                "detections": detections, "candidate_detections": validated_candidates, "rejected_detections": rejected,
                "annotated_image_filename": Path(annotated_path).name if annotated_path and detections else None,
                "model_backend": self.backend, "segmentation_enabled": any(d["segmentation_available"] for d in detections),
                "timings": timings, "overlap_policy": "Predictions from different models are not deduplicated or merged."}
