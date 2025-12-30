"""
TensorRT Engine Wrapper for Edge AI Inference.

This module provides a base class for TensorRT inference engines with:
- Automatic buffer management
- CUDA stream handling
- Memory-efficient inference
- Support for FP32, FP16, and INT8 precision
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import logging

logger = logging.getLogger(__name__)


@dataclass
class TensorRTConfig:
    """Configuration for TensorRT engine.

    Attributes:
        engine_path: Path to the serialized TensorRT engine file (.engine)
        input_shape: Expected input shape (C, H, W) without batch dimension
        precision: Model precision - "fp32", "fp16", or "int8"
        max_batch_size: Maximum batch size for inference
        workspace_size: TensorRT workspace size in bytes (default 1GB)
        device_id: CUDA device ID to use
        input_names: Optional list of input tensor names
        output_names: Optional list of output tensor names
    """
    engine_path: str
    input_shape: Tuple[int, ...]
    precision: str = "fp16"
    max_batch_size: int = 1
    workspace_size: int = 1 << 30  # 1GB
    device_id: int = 0
    input_names: List[str] = field(default_factory=lambda: ["input"])
    output_names: List[str] = field(default_factory=lambda: ["output"])


class BaseTensorRTEngine(ABC):
    """
    Base class for TensorRT inference engines.

    Provides unified interface for all Edge AI projects with:
    - Automatic CUDA buffer allocation
    - Asynchronous inference with CUDA streams
    - Memory-efficient processing

    Subclasses must implement:
    - preprocess(): Convert input image to model input format
    - postprocess(): Convert model output to desired format

    Example:
        >>> class YOLODetector(BaseTensorRTEngine):
        ...     def preprocess(self, image):
        ...         # Resize, normalize, transpose
        ...         return preprocessed
        ...
        ...     def postprocess(self, outputs):
        ...         # Apply NMS, filter by confidence
        ...         return detections
        >>>
        >>> config = TensorRTConfig(
        ...     engine_path="model.engine",
        ...     input_shape=(3, 640, 640)
        ... )
        >>> detector = YOLODetector(config)
        >>> detector.initialize()
        >>> results = detector.predict(image)
    """

    def __init__(self, config: TensorRTConfig):
        """Initialize the TensorRT engine.

        Args:
            config: TensorRT configuration
        """
        self.config = config
        self.engine = None
        self.context = None
        self.stream = None
        self.bindings: Dict[str, Any] = {}
        self._initialized = False
        self._preprocess_info: Dict[str, Any] = {}

    def initialize(self) -> None:
        """Initialize TensorRT engine and allocate CUDA buffers.

        This method:
        1. Loads the serialized TensorRT engine
        2. Creates execution context
        3. Allocates host and device memory for inputs/outputs
        4. Creates CUDA stream for async execution

        Raises:
            RuntimeError: If engine loading fails
            ImportError: If TensorRT or PyCUDA is not available
        """
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "TensorRT and PyCUDA are required for inference. "
                "Install with: pip install tensorrt pycuda"
            ) from e

        logger.info(f"Loading TensorRT engine from {self.config.engine_path}")

        # Create TensorRT logger
        trt_logger = trt.Logger(trt.Logger.WARNING)

        # Load engine
        with open(self.config.engine_path, "rb") as f:
            runtime = trt.Runtime(trt_logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())

        if self.engine is None:
            raise RuntimeError(f"Failed to load engine: {self.config.engine_path}")

        # Create execution context
        self.context = self.engine.create_execution_context()

        # Create CUDA stream
        self.stream = cuda.Stream()

        # Allocate buffers
        self._allocate_buffers()

        self._initialized = True
        logger.info(f"TensorRT engine initialized successfully")

    def _allocate_buffers(self) -> None:
        """Allocate host and device memory for inputs and outputs."""
        import tensorrt as trt
        import pycuda.driver as cuda

        self.bindings = {
            "host_inputs": [],
            "device_inputs": [],
            "host_outputs": [],
            "device_outputs": [],
            "input_shapes": [],
            "output_shapes": [],
            "binding_addrs": [],
        }

        for i in range(self.engine.num_io_tensors):
            tensor_name = self.engine.get_tensor_name(i)
            tensor_shape = self.engine.get_tensor_shape(tensor_name)
            tensor_dtype = self.engine.get_tensor_dtype(tensor_name)
            tensor_mode = self.engine.get_tensor_mode(tensor_name)

            # Handle dynamic shapes (replace -1 with max_batch_size)
            shape = list(tensor_shape)
            if shape[0] == -1:
                shape[0] = self.config.max_batch_size
            shape = tuple(shape)

            # Convert TensorRT dtype to numpy dtype
            np_dtype = self._trt_to_numpy_dtype(tensor_dtype)

            # Calculate buffer size
            size = int(np.prod(shape))
            nbytes = size * np_dtype.itemsize

            # Allocate host (pinned) and device memory
            host_mem = cuda.pagelocked_empty(size, np_dtype)
            device_mem = cuda.mem_alloc(nbytes)

            if tensor_mode == trt.TensorIOMode.INPUT:
                self.bindings["host_inputs"].append(host_mem)
                self.bindings["device_inputs"].append(device_mem)
                self.bindings["input_shapes"].append(shape)
                logger.debug(f"Input '{tensor_name}': shape={shape}, dtype={np_dtype}")
            else:
                self.bindings["host_outputs"].append(host_mem)
                self.bindings["device_outputs"].append(device_mem)
                self.bindings["output_shapes"].append(shape)
                logger.debug(f"Output '{tensor_name}': shape={shape}, dtype={np_dtype}")

            self.bindings["binding_addrs"].append(int(device_mem))

    @staticmethod
    def _trt_to_numpy_dtype(trt_dtype) -> np.dtype:
        """Convert TensorRT dtype to numpy dtype."""
        import tensorrt as trt

        mapping = {
            trt.float32: np.float32,
            trt.float16: np.float16,
            trt.int32: np.int32,
            trt.int8: np.int8,
            trt.bool: np.bool_,
        }
        return np.dtype(mapping.get(trt_dtype, np.float32))

    def infer(self, inputs: np.ndarray) -> List[np.ndarray]:
        """Run inference on preprocessed input data.

        Args:
            inputs: Preprocessed input array with shape (batch, C, H, W)

        Returns:
            List of output arrays from the model

        Raises:
            RuntimeError: If engine is not initialized
        """
        import pycuda.driver as cuda

        if not self._initialized:
            raise RuntimeError(
                "Engine not initialized. Call initialize() first."
            )

        # Ensure inputs are contiguous
        inputs = np.ascontiguousarray(inputs)

        # Copy input to host buffer
        np.copyto(self.bindings["host_inputs"][0], inputs.ravel())

        # Transfer input from host to device
        cuda.memcpy_htod_async(
            self.bindings["device_inputs"][0],
            self.bindings["host_inputs"][0],
            self.stream
        )

        # Set tensor addresses for TensorRT 10.x
        for i, addr in enumerate(self.bindings["binding_addrs"]):
            tensor_name = self.engine.get_tensor_name(i)
            self.context.set_tensor_address(tensor_name, addr)

        # Execute inference
        self.context.execute_async_v3(stream_handle=self.stream.handle)

        # Transfer outputs from device to host
        outputs = []
        for i, (host_out, device_out, shape) in enumerate(zip(
            self.bindings["host_outputs"],
            self.bindings["device_outputs"],
            self.bindings["output_shapes"]
        )):
            cuda.memcpy_dtoh_async(host_out, device_out, self.stream)

        # Synchronize stream
        self.stream.synchronize()

        # Reshape outputs
        for host_out, shape in zip(
            self.bindings["host_outputs"],
            self.bindings["output_shapes"]
        ):
            outputs.append(host_out.reshape(shape).copy())

        return outputs

    def infer_batch(self, inputs: List[np.ndarray]) -> List[List[np.ndarray]]:
        """Run batched inference on multiple inputs.

        Args:
            inputs: List of preprocessed input arrays

        Returns:
            List of output lists, one per input
        """
        # Stack inputs into batch
        batch = np.stack(inputs, axis=0)

        # Run inference
        outputs = self.infer(batch)

        # Split outputs by batch
        batch_outputs = []
        batch_size = len(inputs)
        for i in range(batch_size):
            sample_outputs = [out[i:i+1] for out in outputs]
            batch_outputs.append(sample_outputs)

        return batch_outputs

    @abstractmethod
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Preprocess input image for inference.

        This method should:
        - Resize image to model input size
        - Normalize pixel values
        - Convert color space if needed (BGR to RGB)
        - Transpose to NCHW format
        - Add batch dimension

        Args:
            image: Input image as numpy array (H, W, C) in BGR format

        Returns:
            Preprocessed image ready for inference (1, C, H, W)
        """
        pass

    @abstractmethod
    def postprocess(self, outputs: List[np.ndarray]) -> Any:
        """Postprocess model outputs.

        This method should:
        - Decode model predictions
        - Apply confidence thresholding
        - Apply NMS if needed
        - Convert to final output format

        Args:
            outputs: Raw model outputs from inference

        Returns:
            Processed results in desired format
        """
        pass

    def predict(self, image: np.ndarray) -> Any:
        """Full inference pipeline: preprocess -> infer -> postprocess.

        Args:
            image: Input image as numpy array (H, W, C) in BGR format

        Returns:
            Processed prediction results
        """
        preprocessed = self.preprocess(image)
        outputs = self.infer(preprocessed)
        return self.postprocess(outputs)

    def warmup(self, iterations: int = 10) -> None:
        """Warm up the engine with dummy inference runs.

        This helps ensure consistent performance for the first real inference.

        Args:
            iterations: Number of warmup iterations
        """
        if not self._initialized:
            raise RuntimeError("Engine not initialized. Call initialize() first.")

        logger.info(f"Warming up engine with {iterations} iterations...")

        # Create dummy input
        input_shape = (1,) + self.config.input_shape
        dummy_input = np.random.randn(*input_shape).astype(np.float32)

        for _ in range(iterations):
            _ = self.infer(dummy_input)

        logger.info("Warmup complete")

    def get_input_shape(self) -> Tuple[int, ...]:
        """Get the expected input shape (without batch dimension)."""
        return self.config.input_shape

    def get_output_shapes(self) -> List[Tuple[int, ...]]:
        """Get the output shapes."""
        if not self._initialized:
            return []
        return [tuple(s) for s in self.bindings["output_shapes"]]

    def __del__(self):
        """Cleanup resources."""
        if self.stream is not None:
            try:
                self.stream.synchronize()
            except Exception:
                pass

    def __enter__(self):
        """Context manager entry."""
        if not self._initialized:
            self.initialize()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        pass


class TensorRTEngineBuilder:
    """Utility class for building TensorRT engines from ONNX models.

    Example:
        >>> builder = TensorRTEngineBuilder()
        >>> builder.build(
        ...     onnx_path="model.onnx",
        ...     engine_path="model.engine",
        ...     precision="fp16"
        ... )
    """

    @staticmethod
    def build(
        onnx_path: str,
        engine_path: str,
        precision: str = "fp16",
        max_batch_size: int = 1,
        workspace_size_gb: float = 4.0,
        calibration_data_path: Optional[str] = None,
        verbose: bool = False,
    ) -> str:
        """Build TensorRT engine from ONNX model.

        Args:
            onnx_path: Path to ONNX model
            engine_path: Output path for TensorRT engine
            precision: "fp32", "fp16", or "int8"
            max_batch_size: Maximum batch size
            workspace_size_gb: Workspace size in GB
            calibration_data_path: Path to calibration data (required for INT8)
            verbose: Enable verbose logging

        Returns:
            Path to the built engine
        """
        import tensorrt as trt

        logger.info(f"Building TensorRT engine from {onnx_path}")
        logger.info(f"Precision: {precision}, Max batch size: {max_batch_size}")

        # Create logger
        log_level = trt.Logger.VERBOSE if verbose else trt.Logger.INFO
        trt_logger = trt.Logger(log_level)

        # Create builder
        builder = trt.Builder(trt_logger)
        network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        network = builder.create_network(network_flags)
        parser = trt.OnnxParser(network, trt_logger)

        # Parse ONNX
        logger.info("Parsing ONNX model...")
        with open(onnx_path, "rb") as f:
            if not parser.parse(f.read()):
                errors = []
                for i in range(parser.num_errors):
                    errors.append(str(parser.get_error(i)))
                raise RuntimeError(f"ONNX parsing failed: {errors}")

        # Builder config
        config = builder.create_builder_config()
        config.set_memory_pool_limit(
            trt.MemoryPoolType.WORKSPACE,
            int(workspace_size_gb * (1 << 30))
        )

        # Set precision
        if precision == "fp16":
            if builder.platform_has_fast_fp16:
                config.set_flag(trt.BuilderFlag.FP16)
                logger.info("FP16 mode enabled")
            else:
                logger.warning("FP16 not supported, using FP32")
        elif precision == "int8":
            if builder.platform_has_fast_int8:
                config.set_flag(trt.BuilderFlag.INT8)
                if calibration_data_path:
                    # TODO: Add calibration support
                    logger.warning("INT8 calibration not yet implemented")
                logger.info("INT8 mode enabled")
            else:
                logger.warning("INT8 not supported, falling back to FP16")
                if builder.platform_has_fast_fp16:
                    config.set_flag(trt.BuilderFlag.FP16)

        # Build engine
        logger.info("Building engine (this may take several minutes)...")
        serialized_engine = builder.build_serialized_network(network, config)

        if serialized_engine is None:
            raise RuntimeError("Engine build failed")

        # Save engine
        with open(engine_path, "wb") as f:
            f.write(serialized_engine)

        logger.info(f"Engine saved to {engine_path}")
        return engine_path
