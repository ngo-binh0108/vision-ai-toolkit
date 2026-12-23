"""Small helpers shared by all tasks."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Union

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}

ImageLike = Union[str, Path, Image.Image, np.ndarray]


def load_image(image: ImageLike) -> Image.Image:
    """Open a path, numpy array or PIL image and return an RGB PIL image."""
    if isinstance(image, Image.Image):
        img = image
    elif isinstance(image, np.ndarray):
        img = Image.fromarray(image)
    else:
        img = Image.open(image)
    return img.convert("RGB")


def parse_labels(text: Union[str, Iterable[str]]) -> list[str]:
    """Split 'cat, dog; red car' (or a list) into clean, unique labels, keeping order."""
    parts = re.split(r"[,;\n]", text) if isinstance(text, str) else list(text)
    labels: list[str] = []
    for part in parts:
        label = part.strip()
        if label and label.lower() not in {l.lower() for l in labels}:
            labels.append(label)
    return labels


def list_images(folder: Union[str, Path]) -> list[Path]:
    """All image files under a folder, recursively, sorted."""
    root = Path(folder)
    if not root.is_dir():
        return []
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file())


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(norm, 1e-12, None)


def softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(x - x.max())
    return e / e.sum()
