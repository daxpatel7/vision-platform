from pathlib import Path

from ultralytics import YOLO

from core.base_module import BaseModule

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def find_weights():
    """Look for fruit_detector.pt anywhere under the models/ folder."""
    matches = sorted((PROJECT_ROOT / "models").rglob("fruit_detector.pt"))
    if not matches:
        raise FileNotFoundError("fruit_detector.pt not found under the models/ folder")
    return matches[0]


class FruitDetector(BaseModule):
    """One-class detector: finds fruits of any kind. It does not judge freshness."""

    name = "fruit_detector"

    def load(self):
        self.model = YOLO(str(find_weights()))

    def predict(self, image, conf=0.25):
        result = self.model.predict(image, conf=conf, verbose=False)[0]
        return [{
            "label": "fruit",
            "confidence": round(float(box.conf), 3),
            "box": [round(v, 1) for v in box.xyxy[0].tolist()],
        } for box in result.boxes]
