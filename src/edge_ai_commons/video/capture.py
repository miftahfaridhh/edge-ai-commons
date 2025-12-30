"""
Video Capture - Unified video capture interface for webcams, RTSP, and video files.

Supports:
- USB/CSI webcams
- RTSP streams
- Video files
- GStreamer pipelines (for Jetson)
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple, Iterator, Callable
import threading
import queue
import time
import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class VideoSource(Enum):
    """Video source types."""
    WEBCAM = "webcam"
    RTSP = "rtsp"
    FILE = "file"
    GSTREAMER = "gstreamer"


@dataclass
class CameraConfig:
    """Configuration for video capture.

    Attributes:
        source: Video source path/URL/index
        source_type: Type of video source
        width: Desired capture width
        height: Desired capture height
        fps: Desired frame rate
        buffer_size: Frame buffer size for async capture
        auto_reconnect: Automatically reconnect on failure
        reconnect_delay: Delay between reconnection attempts (seconds)
        use_gstreamer: Use GStreamer backend (recommended for Jetson)
    """
    source: str = "0"
    source_type: VideoSource = VideoSource.WEBCAM
    width: int = 1280
    height: int = 720
    fps: int = 30
    buffer_size: int = 2
    auto_reconnect: bool = True
    reconnect_delay: float = 1.0
    use_gstreamer: bool = False
    flip_method: int = 0  # For CSI cameras: 0=none, 2=180


class VideoCapture:
    """
    Unified video capture interface.

    Provides consistent API for capturing frames from various sources:
    - USB webcams
    - RTSP/HTTP streams
    - Video files
    - GStreamer pipelines (optimized for Jetson)

    Features:
    - Async frame buffering for consistent FPS
    - Auto-reconnection for streams
    - Frame callbacks for processing
    - Context manager support

    Example:
        >>> config = CameraConfig(source="0", width=1280, height=720)
        >>> with VideoCapture(config) as cap:
        ...     for frame in cap:
        ...         # Process frame
        ...         cv2.imshow("Frame", frame)
        ...         if cv2.waitKey(1) & 0xFF == ord('q'):
        ...             break

    For Jetson with CSI camera:
        >>> config = CameraConfig(
        ...     source="0",
        ...     use_gstreamer=True,
        ...     width=1280,
        ...     height=720
        ... )
        >>> cap = VideoCapture(config)
    """

    def __init__(self, config: CameraConfig):
        """Initialize video capture.

        Args:
            config: Camera configuration
        """
        self.config = config
        self._cap: Optional[cv2.VideoCapture] = None
        self._is_running = False
        self._frame_queue: queue.Queue = queue.Queue(maxsize=config.buffer_size)
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._frame_count = 0
        self._start_time = 0.0
        self._callbacks: list = []

    def _build_gstreamer_pipeline(self) -> str:
        """Build GStreamer pipeline string for Jetson.

        Returns:
            GStreamer pipeline string
        """
        if self.config.source.isdigit():
            # CSI camera
            return (
                f"nvarguscamerasrc sensor-id={self.config.source} ! "
                f"video/x-raw(memory:NVMM), "
                f"width={self.config.width}, height={self.config.height}, "
                f"format=NV12, framerate={self.config.fps}/1 ! "
                f"nvvidconv flip-method={self.config.flip_method} ! "
                f"video/x-raw, width={self.config.width}, height={self.config.height}, "
                f"format=BGRx ! "
                f"videoconvert ! "
                f"video/x-raw, format=BGR ! "
                f"appsink drop=1"
            )
        elif self.config.source.startswith("rtsp://"):
            # RTSP stream
            return (
                f"rtspsrc location={self.config.source} latency=0 ! "
                f"rtph264depay ! h264parse ! nvv4l2decoder ! "
                f"nvvidconv ! "
                f"video/x-raw, width={self.config.width}, height={self.config.height}, "
                f"format=BGRx ! "
                f"videoconvert ! "
                f"video/x-raw, format=BGR ! "
                f"appsink drop=1"
            )
        else:
            # USB camera with GStreamer
            return (
                f"v4l2src device=/dev/video{self.config.source} ! "
                f"video/x-raw, width={self.config.width}, height={self.config.height} ! "
                f"videoconvert ! "
                f"video/x-raw, format=BGR ! "
                f"appsink drop=1"
            )

    def _get_capture_source(self):
        """Get the appropriate capture source."""
        if self.config.use_gstreamer:
            pipeline = self._build_gstreamer_pipeline()
            logger.info(f"Using GStreamer pipeline: {pipeline}")
            return pipeline

        source = self.config.source

        if self.config.source_type == VideoSource.WEBCAM:
            if source.isdigit():
                return int(source)
            return f"/dev/video{source}"

        return source

    def open(self) -> bool:
        """Open the video capture.

        Returns:
            True if successful, False otherwise
        """
        with self._lock:
            if self._cap is not None:
                self._cap.release()

            source = self._get_capture_source()

            if self.config.use_gstreamer:
                self._cap = cv2.VideoCapture(source, cv2.CAP_GSTREAMER)
            else:
                self._cap = cv2.VideoCapture(source)

            if not self._cap.isOpened():
                logger.error(f"Failed to open video source: {source}")
                return False

            # Set properties for non-GStreamer captures
            if not self.config.use_gstreamer:
                self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
                self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
                self._cap.set(cv2.CAP_PROP_FPS, self.config.fps)
                self._cap.set(cv2.CAP_PROP_BUFFERSIZE, self.config.buffer_size)

            # Log actual properties
            actual_width = self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            actual_height = self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            actual_fps = self._cap.get(cv2.CAP_PROP_FPS)
            logger.info(
                f"Opened video capture: {actual_width}x{actual_height} @ {actual_fps}fps"
            )

            return True

    def close(self) -> None:
        """Close the video capture."""
        self.stop()
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None

    def start(self) -> None:
        """Start async frame capture thread."""
        if self._is_running:
            return

        if self._cap is None or not self._cap.isOpened():
            if not self.open():
                raise RuntimeError("Failed to open video capture")

        self._is_running = True
        self._start_time = time.time()
        self._frame_count = 0
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        logger.info("Started async capture thread")

    def stop(self) -> None:
        """Stop async frame capture."""
        self._is_running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

        # Clear queue
        while not self._frame_queue.empty():
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break

    def _capture_loop(self) -> None:
        """Background thread for capturing frames."""
        reconnect_attempts = 0
        max_reconnect_attempts = 10

        while self._is_running:
            with self._lock:
                if self._cap is None or not self._cap.isOpened():
                    if self.config.auto_reconnect:
                        reconnect_attempts += 1
                        if reconnect_attempts > max_reconnect_attempts:
                            logger.error("Max reconnection attempts reached")
                            break
                        logger.warning(
                            f"Reconnecting... (attempt {reconnect_attempts})"
                        )
                        time.sleep(self.config.reconnect_delay)
                        self.open()
                    else:
                        break
                    continue

                ret, frame = self._cap.read()

            if not ret:
                if self.config.source_type == VideoSource.FILE:
                    # End of video file
                    logger.info("End of video file")
                    break
                continue

            reconnect_attempts = 0
            self._frame_count += 1

            # Execute callbacks
            for callback in self._callbacks:
                try:
                    frame = callback(frame)
                except Exception as e:
                    logger.error(f"Callback error: {e}")

            # Add to queue (drop oldest if full)
            try:
                if self._frame_queue.full():
                    try:
                        self._frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                self._frame_queue.put_nowait(frame)
            except queue.Full:
                pass

        logger.info("Capture loop ended")

    def read(self, timeout: float = 1.0) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a frame from the capture.

        For async mode, reads from the frame queue.
        For sync mode, reads directly from capture.

        Args:
            timeout: Timeout in seconds for async reads

        Returns:
            Tuple of (success, frame)
        """
        if self._thread is not None and self._is_running:
            # Async mode - read from queue
            try:
                frame = self._frame_queue.get(timeout=timeout)
                return True, frame
            except queue.Empty:
                return False, None
        else:
            # Sync mode - read directly
            with self._lock:
                if self._cap is None or not self._cap.isOpened():
                    return False, None
                return self._cap.read()

    def read_nowait(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a frame without blocking.

        Returns:
            Tuple of (success, frame)
        """
        if self._thread is not None:
            try:
                frame = self._frame_queue.get_nowait()
                return True, frame
            except queue.Empty:
                return False, None
        else:
            with self._lock:
                if self._cap is None:
                    return False, None
                return self._cap.read()

    def add_callback(self, callback: Callable[[np.ndarray], np.ndarray]) -> None:
        """Add a frame processing callback.

        Callbacks are executed in order on each captured frame.

        Args:
            callback: Function that takes a frame and returns processed frame
        """
        self._callbacks.append(callback)

    def remove_callback(self, callback: Callable) -> None:
        """Remove a frame processing callback."""
        if callback in self._callbacks:
            self._callbacks.remove(callback)

    @property
    def fps(self) -> float:
        """Get current capture FPS."""
        if self._start_time == 0 or self._frame_count == 0:
            return 0.0
        elapsed = time.time() - self._start_time
        return self._frame_count / elapsed if elapsed > 0 else 0.0

    @property
    def frame_count(self) -> int:
        """Get total frames captured."""
        return self._frame_count

    @property
    def is_opened(self) -> bool:
        """Check if capture is opened."""
        return self._cap is not None and self._cap.isOpened()

    @property
    def is_running(self) -> bool:
        """Check if async capture is running."""
        return self._is_running

    @property
    def resolution(self) -> Tuple[int, int]:
        """Get capture resolution (width, height)."""
        if self._cap is None:
            return (0, 0)
        return (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        )

    def __iter__(self) -> Iterator[np.ndarray]:
        """Iterate over frames."""
        if not self._is_running:
            self.start()

        while self._is_running:
            ret, frame = self.read()
            if ret:
                yield frame
            else:
                break

    def __enter__(self) -> "VideoCapture":
        """Context manager entry."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()

    def __del__(self):
        """Destructor."""
        self.close()


def create_webcam_capture(
    device_id: int = 0,
    width: int = 1280,
    height: int = 720,
    fps: int = 30
) -> VideoCapture:
    """Create a webcam capture with default settings.

    Args:
        device_id: Webcam device ID
        width: Capture width
        height: Capture height
        fps: Target frame rate

    Returns:
        Configured VideoCapture instance
    """
    config = CameraConfig(
        source=str(device_id),
        source_type=VideoSource.WEBCAM,
        width=width,
        height=height,
        fps=fps
    )
    return VideoCapture(config)


def create_rtsp_capture(
    url: str,
    width: int = 1920,
    height: int = 1080,
    use_gstreamer: bool = False
) -> VideoCapture:
    """Create an RTSP stream capture.

    Args:
        url: RTSP URL
        width: Target width
        height: Target height
        use_gstreamer: Use GStreamer backend

    Returns:
        Configured VideoCapture instance
    """
    config = CameraConfig(
        source=url,
        source_type=VideoSource.RTSP,
        width=width,
        height=height,
        use_gstreamer=use_gstreamer,
        auto_reconnect=True
    )
    return VideoCapture(config)


def create_file_capture(filepath: str) -> VideoCapture:
    """Create a video file capture.

    Args:
        filepath: Path to video file

    Returns:
        Configured VideoCapture instance
    """
    config = CameraConfig(
        source=filepath,
        source_type=VideoSource.FILE,
        auto_reconnect=False
    )
    return VideoCapture(config)
