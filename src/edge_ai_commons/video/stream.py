"""
Video Stream - HTTP/WebSocket video streaming server.

Provides MJPEG and WebSocket streaming for real-time video display.
"""

from dataclasses import dataclass
from typing import Optional, Callable, Any, Generator
import asyncio
import threading
import queue
import time
import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class StreamConfig:
    """Configuration for video streaming.

    Attributes:
        quality: JPEG quality (1-100)
        max_fps: Maximum frame rate
        resize_width: Optional resize width
        resize_height: Optional resize height
        buffer_size: Frame buffer size
    """
    quality: int = 80
    max_fps: int = 30
    resize_width: Optional[int] = None
    resize_height: Optional[int] = None
    buffer_size: int = 2


class VideoStream:
    """
    Video streaming server for MJPEG and WebSocket streams.

    Provides efficient frame encoding and distribution for web dashboards.

    Example:
        >>> stream = VideoStream(StreamConfig(quality=80, max_fps=30))
        >>> stream.start()
        >>>
        >>> # In capture loop:
        >>> stream.update(frame)
        >>>
        >>> # For MJPEG endpoint:
        >>> @app.get("/video_feed")
        >>> async def video_feed():
        ...     return StreamingResponse(
        ...         stream.generate_mjpeg(),
        ...         media_type="multipart/x-mixed-replace; boundary=frame"
        ...     )
    """

    def __init__(self, config: Optional[StreamConfig] = None):
        """Initialize video stream.

        Args:
            config: Stream configuration
        """
        self.config = config or StreamConfig()
        self._frame: Optional[np.ndarray] = None
        self._encoded_frame: Optional[bytes] = None
        self._lock = threading.Lock()
        self._frame_event = threading.Event()
        self._is_running = False
        self._frame_count = 0
        self._last_frame_time = 0.0
        self._min_frame_interval = 1.0 / self.config.max_fps
        self._subscribers: list = []
        self._frame_queue: queue.Queue = queue.Queue(
            maxsize=self.config.buffer_size
        )

    def start(self) -> None:
        """Start the video stream."""
        self._is_running = True
        logger.info("Video stream started")

    def stop(self) -> None:
        """Stop the video stream."""
        self._is_running = False
        self._frame_event.set()  # Wake up any waiting threads
        logger.info("Video stream stopped")

    def update(self, frame: np.ndarray) -> bool:
        """Update the current frame.

        Args:
            frame: New frame to stream

        Returns:
            True if frame was accepted, False if rate limited
        """
        if not self._is_running:
            return False

        # Rate limiting
        current_time = time.time()
        if current_time - self._last_frame_time < self._min_frame_interval:
            return False

        # Resize if configured
        if self.config.resize_width and self.config.resize_height:
            frame = cv2.resize(
                frame,
                (self.config.resize_width, self.config.resize_height)
            )

        # Encode frame
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, self.config.quality]
        _, encoded = cv2.imencode('.jpg', frame, encode_params)
        encoded_bytes = encoded.tobytes()

        with self._lock:
            self._frame = frame.copy()
            self._encoded_frame = encoded_bytes
            self._frame_count += 1
            self._last_frame_time = current_time

        # Signal new frame
        self._frame_event.set()

        # Notify async subscribers
        for callback in self._subscribers:
            try:
                callback(encoded_bytes)
            except Exception as e:
                logger.error(f"Subscriber callback error: {e}")

        return True

    def get_frame(self) -> Optional[np.ndarray]:
        """Get the current frame.

        Returns:
            Current frame or None if not available
        """
        with self._lock:
            if self._frame is not None:
                return self._frame.copy()
        return None

    def get_encoded_frame(self) -> Optional[bytes]:
        """Get the current JPEG-encoded frame.

        Returns:
            JPEG bytes or None if not available
        """
        with self._lock:
            return self._encoded_frame

    def wait_for_frame(self, timeout: float = 1.0) -> Optional[bytes]:
        """Wait for a new frame.

        Args:
            timeout: Maximum wait time in seconds

        Returns:
            JPEG bytes or None if timeout
        """
        self._frame_event.clear()
        if self._frame_event.wait(timeout):
            return self.get_encoded_frame()
        return None

    def generate_mjpeg(self) -> Generator[bytes, None, None]:
        """Generate MJPEG stream for HTTP streaming.

        Yields:
            MJPEG frame data with boundaries

        Example:
            >>> from fastapi.responses import StreamingResponse
            >>> @app.get("/video")
            >>> async def video():
            ...     return StreamingResponse(
            ...         stream.generate_mjpeg(),
            ...         media_type="multipart/x-mixed-replace; boundary=frame"
            ...     )
        """
        while self._is_running:
            frame_data = self.wait_for_frame(timeout=1.0)
            if frame_data:
                yield (
                    b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n' +
                    frame_data +
                    b'\r\n'
                )

    async def generate_mjpeg_async(self) -> Generator[bytes, None, None]:
        """Async generator for MJPEG stream.

        Yields:
            MJPEG frame data with boundaries
        """
        while self._is_running:
            frame_data = await asyncio.get_event_loop().run_in_executor(
                None, self.wait_for_frame, 1.0
            )
            if frame_data:
                yield (
                    b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n' +
                    frame_data +
                    b'\r\n'
                )

    def subscribe(self, callback: Callable[[bytes], Any]) -> None:
        """Subscribe to frame updates.

        Args:
            callback: Function called with encoded frame bytes
        """
        self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable) -> None:
        """Unsubscribe from frame updates.

        Args:
            callback: Previously registered callback
        """
        if callback in self._subscribers:
            self._subscribers.remove(callback)

    @property
    def frame_count(self) -> int:
        """Get total frames streamed."""
        return self._frame_count

    @property
    def is_running(self) -> bool:
        """Check if stream is running."""
        return self._is_running

    def __enter__(self) -> "VideoStream":
        """Context manager entry."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()


class FrameAnnotator:
    """
    Utility class for annotating frames with detection results.

    Provides consistent visualization across projects.

    Example:
        >>> annotator = FrameAnnotator()
        >>> annotated = annotator.draw_detections(frame, detections)
        >>> annotated = annotator.draw_fps(annotated, fps=30.5)
    """

    DEFAULT_COLORS = [
        (255, 0, 0),    # Red
        (0, 255, 0),    # Green
        (0, 0, 255),    # Blue
        (255, 255, 0),  # Cyan
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Yellow
        (128, 0, 0),    # Dark Red
        (0, 128, 0),    # Dark Green
        (0, 0, 128),    # Dark Blue
        (128, 128, 0),  # Olive
    ]

    def __init__(
        self,
        font: int = cv2.FONT_HERSHEY_SIMPLEX,
        font_scale: float = 0.6,
        thickness: int = 2,
        colors: Optional[list] = None
    ):
        """Initialize annotator.

        Args:
            font: OpenCV font type
            font_scale: Font scale factor
            thickness: Line thickness
            colors: List of BGR colors for classes
        """
        self.font = font
        self.font_scale = font_scale
        self.thickness = thickness
        self.colors = colors or self.DEFAULT_COLORS

    def get_color(self, class_id: int) -> tuple:
        """Get color for class ID."""
        return self.colors[class_id % len(self.colors)]

    def draw_box(
        self,
        frame: np.ndarray,
        box: tuple,
        color: tuple = (0, 255, 0),
        thickness: Optional[int] = None
    ) -> np.ndarray:
        """Draw a bounding box.

        Args:
            frame: Input frame
            box: (x1, y1, x2, y2) coordinates
            color: BGR color
            thickness: Line thickness

        Returns:
            Annotated frame
        """
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(
            frame, (x1, y1), (x2, y2),
            color, thickness or self.thickness
        )
        return frame

    def draw_label(
        self,
        frame: np.ndarray,
        text: str,
        position: tuple,
        color: tuple = (0, 255, 0),
        bg_color: Optional[tuple] = None
    ) -> np.ndarray:
        """Draw a text label.

        Args:
            frame: Input frame
            text: Label text
            position: (x, y) position
            color: Text color (BGR)
            bg_color: Background color (optional)

        Returns:
            Annotated frame
        """
        x, y = map(int, position)

        # Get text size for background
        (text_width, text_height), baseline = cv2.getTextSize(
            text, self.font, self.font_scale, self.thickness
        )

        # Draw background
        if bg_color:
            cv2.rectangle(
                frame,
                (x, y - text_height - baseline),
                (x + text_width, y + baseline),
                bg_color, -1
            )

        # Draw text
        cv2.putText(
            frame, text, (x, y),
            self.font, self.font_scale,
            color, self.thickness
        )

        return frame

    def draw_detection(
        self,
        frame: np.ndarray,
        box: tuple,
        label: str,
        score: float,
        class_id: int = 0
    ) -> np.ndarray:
        """Draw a single detection with box and label.

        Args:
            frame: Input frame
            box: (x1, y1, x2, y2) coordinates
            label: Class label
            score: Confidence score
            class_id: Class ID for color

        Returns:
            Annotated frame
        """
        color = self.get_color(class_id)
        x1, y1, x2, y2 = map(int, box)

        # Draw box
        self.draw_box(frame, box, color)

        # Draw label
        text = f"{label}: {score:.2f}"
        self.draw_label(frame, text, (x1, y1 - 5), color, bg_color=(0, 0, 0))

        return frame

    def draw_detections(
        self,
        frame: np.ndarray,
        boxes: np.ndarray,
        labels: list,
        scores: np.ndarray,
        class_ids: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Draw multiple detections.

        Args:
            frame: Input frame
            boxes: Array of boxes (N, 4)
            labels: List of labels
            scores: Array of scores (N,)
            class_ids: Array of class IDs (N,)

        Returns:
            Annotated frame
        """
        if class_ids is None:
            class_ids = np.zeros(len(boxes), dtype=int)

        for box, label, score, class_id in zip(boxes, labels, scores, class_ids):
            self.draw_detection(frame, box, label, score, class_id)

        return frame

    def draw_fps(
        self,
        frame: np.ndarray,
        fps: float,
        position: tuple = (10, 30)
    ) -> np.ndarray:
        """Draw FPS counter.

        Args:
            frame: Input frame
            fps: Current FPS
            position: (x, y) position

        Returns:
            Annotated frame
        """
        text = f"FPS: {fps:.1f}"
        return self.draw_label(
            frame, text, position,
            color=(0, 255, 0),
            bg_color=(0, 0, 0)
        )

    def draw_info(
        self,
        frame: np.ndarray,
        info: dict,
        start_position: tuple = (10, 30),
        line_height: int = 25
    ) -> np.ndarray:
        """Draw information overlay.

        Args:
            frame: Input frame
            info: Dictionary of key-value pairs to display
            start_position: Starting (x, y) position
            line_height: Vertical spacing between lines

        Returns:
            Annotated frame
        """
        x, y = start_position
        for key, value in info.items():
            text = f"{key}: {value}"
            self.draw_label(
                frame, text, (x, y),
                color=(255, 255, 255),
                bg_color=(0, 0, 0)
            )
            y += line_height

        return frame
