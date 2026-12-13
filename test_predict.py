import sys
import time
from PIL import Image, ImageDraw
from core.registry import get_module

path = sys.argv[1]
img = Image.open(path).convert("RGB")
img.thumbnail((1280, 1280))

det = get_module("freshness")

det.predict(img)  # warm-up, pehli call slow hoti hai
t = time.time()
results = det.predict(img)
print(f"Inference time: {(time.time() - t) * 1000:.0f} ms")
print(f"Detections: {len(results)}")

draw = ImageDraw.Draw(img)
for r in results:
    color = "green" if r["label"].startswith("fresh") else "red"
    draw.rectangle(r["box"], outline=color, width=4)
    draw.text((r["box"][0] + 4, r["box"][1] + 4),
              f'{r["label"]} {r["confidence"]:.2f}', fill=color)
    print(r["label"], r["confidence"])

img.save("output.jpg")
print("Saved: output.jpg")