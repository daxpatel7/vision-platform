from core.base_module import BaseModule
from modules.freshness.detector import FreshnessDetector
from modules.freshness_classifier.classifier import FruitClassifier

CROP_PADDING = 0.10   # keep a little context around each detected box
# Trained on, but no held-out images were left after near-duplicate filtering, so not evaluated
UNEVALUATED_FRUITS = {"Kaki", "Papaya", "Peach", "Pear", "Watermelon"}


class FruitPipeline(BaseModule):
    """Detector finds the fruits (boxes); the classifier judges type and freshness on each crop."""

    name = "pipeline"

    def load(self):
        self.detector = FreshnessDetector()
        self.detector.load()
        self.classifier = FruitClassifier()
        self.classifier.load()

    def predict(self, image, conf=0.25):
        width, height = image.size
        results = []
        for det in self.detector.predict(image, conf=conf):
            x1, y1, x2, y2 = det["box"]
            pad_x, pad_y = (x2 - x1) * CROP_PADDING, (y2 - y1) * CROP_PADDING
            crop = image.crop((max(0, x1 - pad_x), max(0, y1 - pad_y),
                               min(width, x2 + pad_x), min(height, y2 + pad_y)))
            cls = self.classifier.predict(crop)
            results.append({
                "box": det["box"],
                # "label" and "confidence" keep the existing UI helpers (draw_detections, summarize) working
                "label": f'{cls["state"]}-{cls["fruit"].lower()}',
                "confidence": cls["state_confidence"],
                "detector_label": det["label"],
                "detector_confidence": det["confidence"],
                "evaluated": cls["fruit"] not in UNEVALUATED_FRUITS,
                **cls,
            })
        return results
