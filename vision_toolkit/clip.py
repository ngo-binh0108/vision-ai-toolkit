"""CLIP: one pretrained model for zero-shot classification and text/image search."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from PIL import Image

from .config import resolve_device
from .utils import ImageLike, l2_normalize, load_image, softmax


def _features(out, attr: str):
    """get_*_features returns a tensor in older transformers and a ModelOutput in newer ones."""
    if hasattr(out, "detach"):
        return out
    value = getattr(out, attr, None)
    return value if value is not None else out.pooler_output


class ClipEncoder:
    """Embeds images and texts into CLIP's shared space (L2-normalized numpy arrays)."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str = "auto"):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is None:
            import torch  # noqa: F401
            from transformers import CLIPModel, CLIPProcessor

            self.device = resolve_device(self.device)
            self._processor = CLIPProcessor.from_pretrained(self.model_name)
            self._model = CLIPModel.from_pretrained(self.model_name).to(self.device).eval()
        return self._model, self._processor

    @property
    def logit_scale(self) -> float:
        model, _ = self._load()
        return float(model.logit_scale.exp().item())

    def embed_images(self, images: Sequence[ImageLike], batch_size: int = 16) -> np.ndarray:
        import torch

        model, processor = self._load()
        chunks = []
        for i in range(0, len(images), batch_size):
            batch = [load_image(img) for img in images[i : i + batch_size]]
            inputs = processor(images=batch, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                feats = _features(model.get_image_features(**inputs), "image_embeds")
            chunks.append(feats.float().cpu().numpy())
        return l2_normalize(np.concatenate(chunks)) if chunks else np.zeros((0, 0), np.float32)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        import torch

        model, processor = self._load()
        inputs = processor(text=list(texts), return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.inference_mode():
            feats = _features(model.get_text_features(**inputs), "text_embeds")
        return l2_normalize(feats.float().cpu().numpy())


def zero_shot_classify(
    encoder,
    image: ImageLike | Image.Image,
    labels: Sequence[str],
    template: str = "a photo of a {}.",
) -> list[tuple[str, float]]:
    """Score an image against free-text labels. Returns (label, probability), best first."""
    if not labels:
        return []
    image_vec = encoder.embed_images([image])[0]
    text_vecs = encoder.embed_texts([template.format(label) for label in labels])
    probs = softmax(encoder.logit_scale * (text_vecs @ image_vec))
    return sorted(zip(labels, probs.tolist()), key=lambda pair: pair[1], reverse=True)
