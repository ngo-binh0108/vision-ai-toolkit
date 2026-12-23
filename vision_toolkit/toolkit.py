"""One entry point that loads each pretrained model lazily, on first use."""

from __future__ import annotations

from functools import cached_property
from typing import Optional

from .captioner import Captioner
from .clip import ClipEncoder
from .config import Settings
from .detector import Detector
from .search import ImageIndex
from .vqa import VisualQA


class VisionToolkit:
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or Settings()

    @cached_property
    def captioner(self) -> Captioner:
        return Captioner(self.settings.caption_model, self.settings.device)

    @cached_property
    def clip(self) -> ClipEncoder:
        return ClipEncoder(self.settings.clip_model, self.settings.device)

    @cached_property
    def detector(self) -> Detector:
        return Detector(self.settings.detect_model, self.settings.device)

    @cached_property
    def vqa(self) -> VisualQA:
        return VisualQA(self.settings.vqa_model, self.settings.device)

    @cached_property
    def index(self) -> ImageIndex:
        return ImageIndex(self.clip)
