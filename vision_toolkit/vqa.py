"""Visual question answering with pretrained ViLT.

ViLT is called directly (not through `pipeline`) because the `visual-question-answering` pipeline
was removed in transformers v5.
"""

from __future__ import annotations

from typing import Callable, Optional

from .config import resolve_device
from .utils import ImageLike, load_image

# (image, question, top_k) -> list of (answer, score)
AnswerFn = Callable[..., list]


class VisualQA:
    def __init__(
        self,
        model_name: str = "dandelin/vilt-b32-finetuned-vqa",
        device: str = "auto",
        pipe: Optional[AnswerFn] = None,
    ):
        self.model_name = model_name
        self.device = device
        self._pipe = pipe
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is None:
            from transformers import ViltForQuestionAnswering, ViltProcessor

            self.device = resolve_device(self.device)
            self._processor = ViltProcessor.from_pretrained(self.model_name)
            self._model = ViltForQuestionAnswering.from_pretrained(self.model_name).to(self.device).eval()
        return self._model, self._processor

    def _answer(self, image, question: str, top_k: int) -> list[dict]:
        import torch

        model, processor = self._load()
        inputs = processor(images=image, text=question, return_tensors="pt", truncation=True).to(self.device)
        with torch.inference_mode():
            probs = model(**inputs).logits.sigmoid()[0]
        scores, ids = probs.topk(min(top_k, probs.numel()))
        return [
            {"answer": model.config.id2label[i], "score": float(s)}
            for s, i in zip(scores.tolist(), ids.tolist())
        ]

    def ask(self, image: ImageLike, question: str, top_k: int = 3) -> list[tuple[str, float]]:
        """Answer a short question about the image. Returns (answer, score), best first."""
        question = question.strip()
        if not question:
            return []
        answer = self._pipe or self._answer
        raw = answer(image=load_image(image), question=question, top_k=top_k)
        return [(item["answer"], float(item["score"])) for item in raw]
