from pathlib import Path

from ultralytics import YOLO

from core.base_module import BaseModule

WEIGHTS = Path(__file__).parent / "weights" / "best.pt"


class FreshnessDetector(BaseModule):
    name = "freshness"

    def load(self):
        if not WEIGHTS.exists():
            raise FileNotFoundError(f"{WEIGHTS} nahi mili. Pehle Colab se best.pt yahan rakho.")
        self.model = YOLO(str(WEIGHTS))

    def predict(self, image, conf=0.25):
        result = self.model.predict(image, conf=conf, verbose=False)[0]
        detections = []
        for box in result.boxes:
            detections.append({
                "label": result.names[int(box.cls)],
                "confidence": round(float(box.conf), 3),
                "box": [round(v, 1) for v in box.xyxy[0].tolist()],
            })
        return detections