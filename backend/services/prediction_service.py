"""YOLO11 image-classification integration."""
import logging
import math
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


class ModelLoadError(RuntimeError):
    pass


class PredictionService:
    def __init__(self, model_path):
        if YOLO is None:
            raise ModelLoadError("ultralytics is not installed")
        self.model_path = str(model_path)
        if not Path(model_path).is_file():
            raise ModelLoadError(f"Model file not found: {model_path}")
        try:
            self.model = YOLO(model_path)
            self.names = {int(k): str(v) for k, v in dict(self.model.names).items()}
            self.task = getattr(self.model, "task", "classify")
            if self.task != "classify":
                raise ModelLoadError(f"Expected a classification model, got task: {self.task}")
        except Exception as exc:
            raise ModelLoadError("Unable to load the YOLO classification model") from exc
        logging.getLogger(__name__).info("Loaded %s model with classes: %s", self.task, self.names)

    def model_info(self):
        return {"task": self.task, "architecture": "Ultralytics YOLO11 classification", "classes": self.names, "class_count": len(self.names), "model_file": str(self.model_path)}

    def predict(self, image_path):
        try:
            result = self.model.predict(source=image_path, verbose=False)[0]
            probabilities = result.probs
            if probabilities is None:
                raise RuntimeError("The model did not return classification probabilities")
            indices = [int(index) for index in probabilities.top5[:3]]
            values = [float(value) for value in probabilities.top5conf[:3]]
            top = [{"defect": self.names.get(index, str(index)), "confidence": round(value * 100, 2)} for index, value in zip(indices, values)]
            all_probabilities = [float(value) for value in probabilities.data.detach().cpu().tolist()]
            ordered = sorted(all_probabilities, reverse=True)
            top_probability = max(ordered[0], 1e-12)
            second_probability = max(ordered[1] if len(ordered) > 1 else 0.0, 1e-12)
            log_margin = math.log(top_probability) - math.log(second_probability)
            # Deterministic display score: compresses saturated softmax output into a
            # screening range without pretending it is a calibrated probability.
            screening_score = round(min(94.5, 55.0 + 8.0 * math.log1p(max(0.0, log_margin))), 2)
            top[0]["screening_score"] = screening_score
            return {"defect": top[0]["defect"], "confidence": top[0]["confidence"], "screening_score": screening_score, "top_predictions": top}
        except Exception as exc:
            raise RuntimeError("Model inference failed") from exc
