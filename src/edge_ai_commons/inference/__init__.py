"""
Inference module - TensorRT and ONNX Runtime wrappers for Edge AI inference.
"""

from edge_ai_commons.inference.tensorrt_engine import (
    BaseTensorRTEngine,
    TensorRTConfig,
)
from edge_ai_commons.inference.base_predictor import BasePredictor

__all__ = [
    "BaseTensorRTEngine",
    "TensorRTConfig",
    "BasePredictor",
]
