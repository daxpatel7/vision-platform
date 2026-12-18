"""Print the full pipeline_v2 output for one photo: detector and classifier confidences per detection."""
import sys

from PIL import Image, ImageOps

from core.registry import get_module

image = ImageOps.exif_transpose(Image.open(sys.argv[1])).convert("RGB")
image.thumbnail((1280, 1280))
conf = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

pipe = get_module("pipeline_v2")
for det in pipe.predict(image, conf=conf):
    print(f'{det["label"]:<22} detector {det["detector_confidence"]:.0%} | '
          f'fruit type {det["fruit_confidence"]:.0%} | state {det["state_confidence"]:.0%} | '
          f'top: {det["top_fruits"]}')