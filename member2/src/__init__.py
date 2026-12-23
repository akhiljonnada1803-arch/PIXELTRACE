"""PIXELTRACE Member 2 — Image Manipulation Detection & Localization package."""

from .inference import (
    TruForDetector,
    ManipulationDetectorAdapter,
    detect_manipulation,
    get_detector,
)

__all__ = [
    "TruForDetector",
    "ManipulationDetectorAdapter",
    "detect_manipulation",
    "get_detector",
]
