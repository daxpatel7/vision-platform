import sys
import time

from PIL import Image, ImageDraw

from modules.fruit_detector.detector import FruitDetector

img = Image.open(sys.argv[1]).convert("RGB")
img.thumbnail((1280, 1280))
det = FruitDetector()
det.load()
det.predict(img)                      # warm-up: the first call is slow
start = time.time()
boxes = det.predict(img, conf=0.25)
print(f"Detector time: {(time.time() - start) * 1000:.0f} ms | fruits found: {len(boxes)}")
draw = ImageDraw.Draw(img)
for b in boxes:
    print(f'fruit {b["confidence"]:.0%}  box {b["box"]}')
    draw.rectangle(b["box"], outline=(30, 110, 230), width=4)
img.save("output_detector.jpg")
print("Saved: output_detector.jpg")
