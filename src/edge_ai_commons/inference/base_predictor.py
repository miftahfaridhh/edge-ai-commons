"""
Base Predictor - Abstract interface for AI model predictors.

This module provides a unified interface for different inference backends:
- TensorRT
- ONNX Runtime
- PyTorch (for development/testing)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import logging

logger = logging.getLogger(__name__)


class InferenceBackend(Enum):
    """Supported inference backends."""
    TENSORRT = "tensorrt"
    ONNX = "onnx"
    PYTORCH = "pytorch"


@dataclass
class PredictorConfig:
    """Configuration for predictor.

    Attributes:
        model_path: Path to the model file
        backend: Inference backend to use
        device: Device to run inference on ("cuda:0", "cpu")
        input_size: Model input size (height, width)
        confidence_threshold: Minimum confidence for predictions
        nms_threshold: NMS IoU threshold (for detection models)
        class_names: List of class names for the model
    """
    model_path: str
    backend: InferenceBackend = InferenceBackend.TENSORRT
    device: str = "cuda:0"
    input_size: Tuple[int, int] = (640, 640)
    confidence_threshold: float = 0.25
    nms_threshold: float = 0.45
    class_names: Optional[List[str]] = None


class BasePredictor(ABC):
    """
    Abstract base class for AI model predictors.

    Provides a unified interface for:
    - Model initialization
    - Preprocessing
    - Inference
    - Postprocessing

    Subclasses should implement backend-specific logic.

    Example:
        >>> class YOLOPredictor(BasePredictor):
        ...     def _load_model(self):
        ...         # Load YOLO model
        ...         pass
        ...
        ...     def _preprocess(self, image):
        ...         # Preprocess image
        ...         return preprocessed
        ...
        ...     def _infer(self, inputs):
        ...         # Run inference
        ...         return outputs
        ...
        ...     def _postprocess(self, outputs, original_size):
        ...         # Postprocess outputs
        ...         return detections
    """

    def __init__(self, config: PredictorConfig):
        """Initialize the predictor.

        Args:
            config: Predictor configuration
        """
        self.config = config
        self._model = None
        self._initialized = False
        self._preprocess_info: Dict[str, Any] = {}

    @abstractmethod
    def _load_model(self) -> None:
        """Load the model. Implementation specific to backend."""
        pass

    @abstractmethod
    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for inference.

        Args:
            image: Input image (H, W, C) in BGR format

        Returns:
            Preprocessed tensor ready for inference
        """
        pass

    @abstractmethod
    def _infer(self, inputs: np.ndarray) -> Any:
        """Run model inference.

        Args:
            inputs: Preprocessed input tensor

        Returns:
            Raw model outputs
        """
        pass

    @abstractmethod
    def _postprocess(
        self,
        outputs: Any,
        original_size: Tuple[int, int]
    ) -> Any:
        """Postprocess model outputs.

        Args:
            outputs: Raw model outputs
            original_size: Original image size (height, width)

        Returns:
            Processed predictions
        """
        pass

    def initialize(self) -> None:
        """Initialize the predictor by loading the model."""
        if self._initialized:
            logger.warning("Predictor already initialized")
            return

        logger.info(f"Initializing predictor with {self.config.backend.value} backend")
        self._load_model()
        self._initialized = True
        logger.info("Predictor initialized successfully")

    def predict(self, image: np.ndarray) -> Any:
        """Run full prediction pipeline.

        Args:
            image: Input image (H, W, C) in BGR format

        Returns:
            Prediction results
        """
        if not self._initialized:
            raise RuntimeError("Predictor not initialized. Call initialize() first.")

        original_size = image.shape[:2]

        # Preprocess
        inputs = self._preprocess(image)

        # Infer
        outputs = self._infer(inputs)

        # Postprocess
        results = self._postprocess(outputs, original_size)

        return results

    def predict_batch(self, images: List[np.ndarray]) -> List[Any]:
        """Run prediction on multiple images.

        Args:
            images: List of input images

        Returns:
            List of prediction results
        """
        return [self.predict(img) for img in images]

    def warmup(self, iterations: int = 10) -> None:
        """Warm up the model with dummy inferences.

        Args:
            iterations: Number of warmup iterations
        """
        if not self._initialized:
            raise RuntimeError("Predictor not initialized. Call initialize() first.")

        logger.info(f"Warming up with {iterations} iterations...")

        h, w = self.config.input_size
        dummy_image = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)

        for _ in range(iterations):
            _ = self.predict(dummy_image)

        logger.info("Warmup complete")

    @property
    def input_size(self) -> Tuple[int, int]:
        """Get model input size (height, width)."""
        return self.config.input_size

    @property
    def class_names(self) -> Optional[List[str]]:
        """Get class names."""
        return self.config.class_names

    @property
    def num_classes(self) -> int:
        """Get number of classes."""
        if self.config.class_names:
            return len(self.config.class_names)
        return 0

    def __enter__(self):
        """Context manager entry."""
        if not self._initialized:
            self.initialize()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        pass


class DetectionResult:
    """Container for object detection results.

    Attributes:
        boxes: Bounding boxes as numpy array (N, 4) in format [x1, y1, x2, y2]
        scores: Confidence scores as numpy array (N,)
        class_ids: Class IDs as numpy array (N,)
        class_names: Optional class names
    """

    def __init__(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        class_ids: np.ndarray,
        class_names: Optional[List[str]] = None
    ):
        self.boxes = boxes
        self.scores = scores
        self.class_ids = class_ids
        self._class_names = class_names

    @property
    def num_detections(self) -> int:
        """Get number of detections."""
        return len(self.boxes)

    def get_class_name(self, idx: int) -> str:
        """Get class name for detection at index."""
        if self._class_names and 0 <= self.class_ids[idx] < len(self._class_names):
            return self._class_names[int(self.class_ids[idx])]
        return f"class_{self.class_ids[idx]}"

    def filter_by_class(self, class_id: int) -> "DetectionResult":
        """Filter detections by class ID."""
        mask = self.class_ids == class_id
        return DetectionResult(
            boxes=self.boxes[mask],
            scores=self.scores[mask],
            class_ids=self.class_ids[mask],
            class_names=self._class_names
        )

    def filter_by_score(self, min_score: float) -> "DetectionResult":
        """Filter detections by minimum score."""
        mask = self.scores >= min_score
        return DetectionResult(
            boxes=self.boxes[mask],
            scores=self.scores[mask],
            class_ids=self.class_ids[mask],
            class_names=self._class_names
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary format."""
        detections = []
        for i in range(self.num_detections):
            det = {
                "box": self.boxes[i].tolist(),
                "score": float(self.scores[i]),
                "class_id": int(self.class_ids[i]),
                "class_name": self.get_class_name(i)
            }
            detections.append(det)
        return {"detections": detections, "count": self.num_detections}

    def __len__(self) -> int:
        return self.num_detections

    def __repr__(self) -> str:
        return f"DetectionResult(num_detections={self.num_detections})"


class ClassificationResult:
    """Container for classification results.

    Attributes:
        class_id: Predicted class ID
        score: Confidence score
        class_name: Optional class name
        top_k: Top-k predictions as list of (class_id, score) tuples
    """

    def __init__(
        self,
        class_id: int,
        score: float,
        class_name: Optional[str] = None,
        top_k: Optional[List[Tuple[int, float]]] = None
    ):
        self.class_id = class_id
        self.score = score
        self.class_name = class_name
        self.top_k = top_k or [(class_id, score)]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary format."""
        return {
            "class_id": self.class_id,
            "score": self.score,
            "class_name": self.class_name,
            "top_k": [
                {"class_id": c, "score": s}
                for c, s in self.top_k
            ]
        }

    def __repr__(self) -> str:
        name = self.class_name or f"class_{self.class_id}"
        return f"ClassificationResult({name}, score={self.score:.3f})"


class SegmentationResult:
    """Container for segmentation results.

    Attributes:
        mask: Segmentation mask (H, W) with class IDs
        class_ids: Unique class IDs in the mask
        class_names: Optional class names
    """

    def __init__(
        self,
        mask: np.ndarray,
        class_ids: np.ndarray,
        class_names: Optional[List[str]] = None
    ):
        self.mask = mask
        self.class_ids = class_ids
        self._class_names = class_names

    def get_class_mask(self, class_id: int) -> np.ndarray:
        """Get binary mask for specific class."""
        return (self.mask == class_id).astype(np.uint8)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary format (without mask data)."""
        return {
            "class_ids": self.class_ids.tolist(),
            "shape": self.mask.shape,
        }

    def __repr__(self) -> str:
        return f"SegmentationResult(shape={self.mask.shape}, classes={len(self.class_ids)})"
