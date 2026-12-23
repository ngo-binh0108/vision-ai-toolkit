"""Image captioning with pretrained BLIP."""

from __future__ import annotations

from typing import Optional

from .config import resolve_device
from .utils import ImageLike, load_image


class Captioner:
    def __init__(self, model_name: str = "Salesforce/blip-image-captioning-base", device: str = "auto"):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is None:
            from transformers import BlipForConditionalGeneration, BlipProcessor

            self.device = resolve_device(self.device)
            self._processor = BlipProcessor.from_pretrained(self.model_name)
            self._model = BlipForConditionalGeneration.from_pretrained(self.model_name).to(self.device).eval()
        return self._model, self._processor

    def caption(self, image: ImageLike, prompt: Optional[str] = None, max_new_tokens: int = 40) -> str:
        """Describe the image. An optional prompt (e.g. 'a photography of') steers the start."""
        import torch

        model, processor = self._load()
        inputs = processor(images=load_image(image), text=prompt or None, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=3)
        return processor.decode(output[0], skip_special_tokens=True).strip()
