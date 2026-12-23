"""Vision AI Toolkit: computer vision with pretrained models only (no training)."""

from .captioner import Captioner
from .clip import ClipEncoder, zero_shot_classify
from .config import Settings
from .detector import Detection, Detector
from .drawing import draw_detections
from .search import ImageIndex
from .toolkit import VisionToolkit
from .vqa import VisualQA

__all__ = [
    "Captioner",
    "ClipEncoder",
    "Detection",
    "Detector",
    "ImageIndex",
    "Settings",
    "VisionToolkit",
    "VisualQA",
    "draw_detections",
    "zero_shot_classify",
]
__version__ = "0.1.0"
