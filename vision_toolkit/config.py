"""Settings with environment-variable overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    caption_model: str = field(
        default_factory=lambda: _env("CAPTION_MODEL", "Salesforce/blip-image-captioning-base")
    )
    clip_model: str = field(default_factory=lambda: _env("CLIP_MODEL", "openai/clip-vit-base-patch32"))
    detect_model: str = field(
        default_factory=lambda: _env("DETECT_MODEL", "google/owlv2-base-patch16-ensemble")
    )
    vqa_model: str = field(default_factory=lambda: _env("VQA_MODEL", "dandelin/vilt-b32-finetuned-vqa"))
    device: str = field(default_factory=lambda: _env("DEVICE", "auto"))
    detect_threshold: float = field(default_factory=lambda: float(_env("DETECT_THRESHOLD", "0.2")))
    images_dir: str = field(default_factory=lambda: _env("IMAGES_DIR", "samples"))


def resolve_device(device: str = "auto") -> str:
    """Return 'cuda', 'mps' or 'cpu'. 'auto' picks the best available."""
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
