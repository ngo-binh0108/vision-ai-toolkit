"""Draw detection boxes on an image."""

from __future__ import annotations

import colorsys
import hashlib

from PIL import Image, ImageDraw, ImageFont

from .detector import Detection


def label_color(label: str) -> tuple[int, int, int]:
    """A stable, bright color per label."""
    hue = int(hashlib.md5(label.encode()).hexdigest()[:6], 16) / 0xFFFFFF
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return int(r * 255), int(g * 255), int(b * 255)


def draw_detections(image: Image.Image, detections: list[Detection]) -> Image.Image:
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    width = max(2, round(min(out.size) / 200))
    try:
        font = ImageFont.load_default(size=max(12, round(min(out.size) / 35)))
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    for det in detections:
        color = label_color(det.label)
        x0, y0, x1, y1 = det.box
        draw.rectangle([x0, y0, x1, y1], outline=color, width=width)
        text = f"{det.label} {det.score:.2f}"
        tb = draw.textbbox((x0, y0), text, font=font)
        th = tb[3] - tb[1] + 4
        ty = y0 - th if y0 - th >= 0 else y0
        draw.rectangle([x0, ty, x0 + (tb[2] - tb[0]) + 6, ty + th], fill=color)
        draw.text((x0 + 3, ty + 1), text, fill=(0, 0, 0), font=font)
    return out
