"""Run every registered analysis mode on a folder of photos and save a side-by-side comparison.

Usage:
    python compare_modes.py                       # uses data/failure_cases
    python compare_modes.py path/to/folder --conf 0.25
Outputs go to output_compare/ (one comparison image per photo + comparison.csv).
"""
import argparse
import csv
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from core.registry import get_module, list_modules
from core.utils import draw_detections

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PANEL_HEIGHT = 480


def load_image(path):
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    image.thumbnail((1280, 1280))
    return image


def describe(detections):
    if not detections:
        return "no fruit"
    ordered = sorted(detections, key=lambda d: -d["confidence"])
    return "; ".join(f'{d["label"]} {d["confidence"]:.0%}' for d in ordered)


def make_panel(image, title):
    scale = PANEL_HEIGHT / image.height
    resized = image.resize((max(1, round(image.width * scale)), PANEL_HEIGHT))
    canvas = Image.new("RGB", (resized.width, PANEL_HEIGHT + 28), "white")
    canvas.paste(resized, (0, 28))
    ImageDraw.Draw(canvas).text((6, 8), title, fill="black")
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", default="data/failure_cases")
    parser.add_argument("--conf", type=float, default=0.5, help="minimum detection confidence")
    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.exists():
        folder.mkdir(parents=True)
        print(f"Created {folder}. Put your test photos (jpg/png) in it and run the command again.")
        return
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT)
    assert images, f"No images found in {folder}"
    out_dir = Path("output_compare")
    out_dir.mkdir(exist_ok=True)

    modes = list_modules()
    models = {}
    for mode in modes:
        models[mode] = get_module(mode)
        models[mode].predict(Image.new("RGB", (640, 640)), conf=args.conf)   # warm-up
    print("modes:", modes, "| confidence:", args.conf, "| photos:", len(images))

    rows = []
    for path in images:
        image = load_image(path)
        panels = [make_panel(image, f"{path.name} (original)")]
        row = {"image": path.name}
        for mode in modes:
            start = time.time()
            detections = models[mode].predict(image, conf=args.conf)
            elapsed_ms = (time.time() - start) * 1000
            row[f"{mode}_count"] = len(detections)
            row[f"{mode}_result"] = describe(detections)
            row[f"{mode}_ms"] = round(elapsed_ms)
            panels.append(make_panel(draw_detections(image, detections),
                                     f"{mode}: {len(detections)} found, {elapsed_ms:.0f} ms"))
        row["expected"] = ""     # fill in by hand, e.g. "3 rotten apples"
        row["notes"] = ""
        rows.append(row)

        sheet = Image.new("RGB", (sum(p.width for p in panels) + 10 * (len(panels) - 1), panels[0].height), "white")
        x = 0
        for panel in panels:
            sheet.paste(panel, (x, 0))
            x += panel.width + 10
        sheet.save(out_dir / f"{path.stem}_compare.jpg", quality=90)
        print(f"\n{path.name}")
        for mode in modes:
            print(f'  {mode:<12} {row[f"{mode}_count"]} found | {row[f"{mode}_result"]}')

    with open(out_dir / "comparison.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== summary ===")
    for mode in modes:
        empty = sum(1 for r in rows if r[f"{mode}_count"] == 0)
        avg_ms = sum(r[f"{mode}_ms"] for r in rows) / len(rows)
        print(f"{mode:<12} photos with no detection: {empty}/{len(rows)} | average time: {avg_ms:.0f} ms")
    print("Saved to", out_dir.resolve())


if __name__ == "__main__":
    main()