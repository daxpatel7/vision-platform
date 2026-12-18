import sys

from PIL import Image

from modules.freshness_classifier.classifier import FruitClassifier
from modules.freshness_classifier.explain import explain_state

clf = FruitClassifier()
clf.load()
image = Image.open(sys.argv[1]).convert("RGB")
print(clf.predict(image))
explain_state(clf, image).save("output_explain.jpg")
print("Saved: output_explain.jpg")
