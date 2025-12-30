"""
Video module - Video capture and streaming utilities.
"""

from edge_ai_commons.video.capture import (
    VideoCapture,
    VideoSource,
    CameraConfig,
)
from edge_ai_commons.video.stream import VideoStream
from edge_ai_commons.video.transforms import (
    resize_with_letterbox,
    resize_with_pad,
    normalize_image,
)

__all__ = [
    "VideoCapture",
    "VideoSource",
    "CameraConfig",
    "VideoStream",
    "resize_with_letterbox",
    "resize_with_pad",
    "normalize_image",
]
