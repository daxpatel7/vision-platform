from PIL import ImageDraw, ImageFont

FRESH_COLOR = (34, 160, 70)
ROTTEN_COLOR = (220, 50, 47)


def _get_font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_detections(image, detections):
    """Photo pe boxes aur labels draw karke nayi image return karta hai."""
    img = image.copy()
    draw = ImageDraw.Draw(img)
    line_w = max(2, img.width // 250)
    font = _get_font(max(14, img.width // 45))

    for d in detections:
        color = FRESH_COLOR if d["label"].startswith("fresh") else ROTTEN_COLOR
        x1, y1, x2, y2 = d["box"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)
        text = f'{d["label"]} {d["confidence"]:.2f}'
        tb = draw.textbbox((x1, y1), text, font=font)
        draw.rectangle([tb[0], tb[1] - 2, tb[2] + 4, tb[3] + 2], fill=color)
        draw.text((x1 + 2, y1), text, fill="white", font=font)
    return img


def summarize(detections):
    """Total, fresh, rotten aur fruit-wise count nikalta hai."""
    by_fruit = {}
    for d in detections:
        status, fruit = d["label"].split("-", 1)
        by_fruit.setdefault(fruit, {"fresh": 0, "rotten": 0})[status] += 1
    return {
        "total": len(detections),
        "fresh": sum(v["fresh"] for v in by_fruit.values()),
        "rotten": sum(v["rotten"] for v in by_fruit.values()),
        "by_fruit": by_fruit,
    }