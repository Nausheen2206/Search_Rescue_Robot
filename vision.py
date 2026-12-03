"""YOLO inference wrapper."""

from pathlib import Path
from config import MODEL_PATH, CONFIDENCE_THRESHOLD, INFERENCE_SIZE


class VisionDetector:
    def __init__(self, model_path=MODEL_PATH):
        from ultralytics import YOLO

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}. Copy best.pt into the models folder."
            )
        self.model = YOLO(str(model_path))

    def detect(self, frame):
        """Return a list of detections: {label, confidence, box}."""
        results = self.model.predict(
            source=frame,
            conf=CONFIDENCE_THRESHOLD,
            imgsz=INFERENCE_SIZE,
            verbose=False,
        )
        detections = []
        for result in results:
            names = result.names
            if result.boxes is None:
                continue
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                xyxy = [int(v) for v in box.xyxy[0].tolist()]
                label = names[class_id]
                detections.append({
                    "label": str(label),
                    "confidence": confidence,
                    "box": xyxy,
                })
        return detections
