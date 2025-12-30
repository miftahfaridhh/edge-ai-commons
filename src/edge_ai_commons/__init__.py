"""
Edge AI Commons - Shared components for Edge AI portfolio projects.

This package provides reusable components for building Edge AI applications:
- TensorRT inference engine wrappers
- Video capture and streaming utilities
- FastAPI base application and WebSocket manager
- Performance metrics collection
- Database utilities
- Common utility functions
"""

__version__ = "0.1.0"
__author__ = "Muhammad Miftah Faridh"

from edge_ai_commons.inference import (
    BaseTensorRTEngine,
    TensorRTConfig,
    BasePredictor,
)
from edge_ai_commons.video import (
    VideoCapture,
    VideoStream,
)
from edge_ai_commons.metrics import (
    MetricsCollector,
    FPSCounter,
    LatencyTracker,
)

__all__ = [
    # Inference
    "BaseTensorRTEngine",
    "TensorRTConfig",
    "BasePredictor",
    # Video
    "VideoCapture",
    "VideoStream",
    # Metrics
    "MetricsCollector",
    "FPSCounter",
    "LatencyTracker",
]
