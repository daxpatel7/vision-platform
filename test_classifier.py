import sys

from PIL import Image

from modules.freshness_classifier.classifier import FruitClassifier

clf = FruitClassifier()
clf.load()
for path in sys.argv[1:]:
    result = clf.predict(Image.open(path))
    print(path)
    print("  state:", result["state"], f'({result["state_confidence"]:.0%})')
    print("  top fruits:", result["top_fruits"])
