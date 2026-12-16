import sys
import time

from PIL import Image

from core.registry import get_module
from core.utils import draw_detections

img = Image.open(sys.argv[1]).convert("RGB")
img.thumbnail((1280, 1280))

pipe = get_module("pipeline")
pipe.predict(img)                      # warm-up: the first call is slow
start = time.time()
results = pipe.predict(img)
print(f"Pipeline time: {(time.time() - start) * 1000:.0f} ms | detections: {len(results)}")
for r in results:
    print(f'{r["label"]:<24} state {r["state_confidence"]:.0%} | detector said: {r["detector_label"]} ({r["detector_confidence"]:.0%})')

draw_detections(img, results).save("output_pipeline.jpg")
print("Saved: output_pipeline.jpg")
