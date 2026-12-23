"""Open-vocabulary object detection with pretrained OWLv2: find anything you can name."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .config import resolve_device
from .utils import ImageLike, load_image


@dataclass
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]  # xmin, ymin, xmax, ymax in pixels


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def non_max_suppression(detections: list[Detection], iou_threshold: float = 0.5) -> list[Detection]:
    """Drop overlapping boxes of the same label, keeping the highest score."""
    kept: list[Detection] = []
    for det in sorted(detections, key=lambda d: d.score, reverse=True):
        if all(k.label != det.label or iou(k.box, det.box) < iou_threshold for k in kept):
            kept.append(det)
    return kept


def parse_pipeline_output(raw: list[dict], threshold: float) -> list[Detection]:
    detections = []
    for item in raw:
        if item["score"] < threshold:
            continue
        b = item["box"]
        detections.append(
            Detection(item["label"], float(item["score"]), (b["xmin"], b["ymin"], b["xmax"], b["ymax"]))
        )
    return detections


class Detector:
    def __init__(
        self,
        model_name: str = "google/owlv2-base-patch16-ensemble",
        device: str = "auto",
        pipe=None,
    ):
        self.model_name = model_name
        self.device = device
        self._pipe = pipe

    def _load(self):
        if self._pipe is None:
            from transformers import pipeline

            self.device = resolve_device(self.device)
            self._pipe = pipeline("zero-shot-object-detection", model=self.model_name, device=self.device)
        return self._pipe

    def detect(
        self,
        image: ImageLike,
        labels: Sequence[str],
        threshold: float = 0.2,
        iou_threshold: Optional[float] = 0.5,
    ) -> list[Detection]:
        if not labels:
            return []
        img = load_image(image)
        raw = self._load()(img, candidate_labels=list(labels), threshold=threshold)
        detections = parse_pipeline_output(raw, threshold)
        if iou_threshold is not None:
            detections = non_max_suppression(detections, iou_threshold)
        return detections


def count_by_label(detections: list[Detection]) -> dict[str, int]:
    labels, counts = np.unique([d.label for d in detections], return_counts=True) if detections else ([], [])
    return {str(l): int(c) for l, c in zip(labels, counts)}
