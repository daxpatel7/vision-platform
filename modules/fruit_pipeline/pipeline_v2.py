from core.base_module import BaseModule
from modules.freshness_classifier.classifier import FruitClassifier
from modules.fruit_detector.detector import FruitDetector

CROP_PADDING = 0.10            # keep a little context around each detected box
FRUIT_UNCERTAIN_BELOW = 0.60   # classifier is unsure which fruit it is: flag it in the UI
# Rejection rule: drop a box only when BOTH models are unsure about it
MIN_DETECTOR_CONF = 0.60
MIN_FRUIT_CONF = 0.60
# Trained on, but no held-out images were left after near-duplicate filtering, so not evaluated
UNEVALUATED_FRUITS = {"Kaki", "Papaya", "Peach", "Pear", "Watermelon"}


class FruitPipelineV2(BaseModule):
    """New one-class detector finds the fruits; the classifier judges type and freshness on each crop."""

    name = "pipeline_v2"

    def load(self):
        self.detector = FruitDetector()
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
            if det["confidence"] < MIN_DETECTOR_CONF and cls["fruit_confidence"] < MIN_FRUIT_CONF:
                continue   # both models unsure: most likely not a fruit
            results.append({
                "box": det["box"],
                # "label" and "confidence" keep the existing UI helpers (draw_detections, summarize) working
                "label": f'{cls["state"]}-{cls["fruit"].lower()}',
                "confidence": cls["state_confidence"],
                "detector_confidence": det["confidence"],
                "fruit_uncertain": cls["fruit_confidence"] < FRUIT_UNCERTAIN_BELOW,
                "evaluated": cls["fruit"] not in UNEVALUATED_FRUITS,
                "freshness_score": round(100 * (1 - cls["rotten_probability"])),
                **cls,
            })
        return results
