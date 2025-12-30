"""
Metrics Collector - Performance metrics collection and analysis.

Provides:
- Thread-safe metrics collection
- Sliding window statistics
- FPS and latency tracking
- GPU monitoring (for Jetson and desktop)
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional
import statistics
import threading
import time
import logging

logger = logging.getLogger(__name__)


@dataclass
class MetricSample:
    """Single metric sample with timestamp.

    Attributes:
        value: The metric value
        timestamp: Unix timestamp when recorded
    """
    value: float
    timestamp: float = field(default_factory=time.time)


@dataclass
class MetricStats:
    """Computed statistics for a metric.

    Attributes:
        current: Most recent value
        mean: Average value
        min: Minimum value
        max: Maximum value
        std: Standard deviation
        count: Number of samples
    """
    current: float
    mean: float
    min: float
    max: float
    std: float
    count: int

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            "current": round(self.current, 3),
            "mean": round(self.mean, 3),
            "min": round(self.min, 3),
            "max": round(self.max, 3),
            "std": round(self.std, 3),
            "count": self.count
        }


class MetricsCollector:
    """
    Collects and computes performance metrics.

    Thread-safe metric collection with sliding window statistics.

    Example:
        >>> collector = MetricsCollector(window_size=100)
        >>>
        >>> # Record metrics
        >>> collector.record("inference_ms", 15.5)
        >>> collector.record("fps", 30.2)
        >>>
        >>> # Get statistics
        >>> stats = collector.get_stats("inference_ms")
        >>> print(f"Mean latency: {stats.mean}ms")
        >>>
        >>> # Get all metrics
        >>> all_stats = collector.get_all_stats()
    """

    def __init__(self, window_size: int = 100):
        """Initialize metrics collector.

        Args:
            window_size: Number of samples to keep per metric
        """
        self.window_size = window_size
        self._metrics: Dict[str, Deque[MetricSample]] = {}
        self._lock = threading.Lock()
        self._start_time = time.time()

    def record(self, name: str, value: float) -> None:
        """Record a metric value.

        Args:
            name: Metric name
            value: Metric value
        """
        with self._lock:
            if name not in self._metrics:
                self._metrics[name] = deque(maxlen=self.window_size)
            self._metrics[name].append(MetricSample(value=value))

    def get_stats(self, name: str) -> Optional[MetricStats]:
        """Get statistics for a metric.

        Args:
            name: Metric name

        Returns:
            MetricStats or None if metric doesn't exist
        """
        with self._lock:
            if name not in self._metrics or not self._metrics[name]:
                return None

            values = [s.value for s in self._metrics[name]]
            return MetricStats(
                current=values[-1],
                mean=statistics.mean(values),
                min=min(values),
                max=max(values),
                std=statistics.stdev(values) if len(values) > 1 else 0.0,
                count=len(values)
            )

    def get_all_stats(self) -> Dict[str, MetricStats]:
        """Get statistics for all metrics.

        Returns:
            Dictionary of metric names to MetricStats
        """
        stats = {}
        for name in list(self._metrics.keys()):
            stat = self.get_stats(name)
            if stat:
                stats[name] = stat
        return stats

    def get_current(self, name: str) -> Optional[float]:
        """Get most recent value for a metric.

        Args:
            name: Metric name

        Returns:
            Current value or None
        """
        with self._lock:
            if name not in self._metrics or not self._metrics[name]:
                return None
            return self._metrics[name][-1].value

    def reset(self, name: Optional[str] = None) -> None:
        """Reset metrics.

        Args:
            name: Specific metric to reset, or None for all
        """
        with self._lock:
            if name:
                if name in self._metrics:
                    self._metrics[name].clear()
            else:
                self._metrics.clear()

    def to_dict(self) -> Dict[str, Dict[str, float]]:
        """Export all stats as dictionary.

        Returns:
            Nested dictionary of metric stats
        """
        return {
            name: stats.to_dict()
            for name, stats in self.get_all_stats().items()
        }

    @property
    def uptime(self) -> float:
        """Get collector uptime in seconds."""
        return time.time() - self._start_time

    @property
    def metric_names(self) -> List[str]:
        """Get list of all metric names."""
        return list(self._metrics.keys())


class FPSCounter:
    """
    Accurate FPS counter using sliding window.

    Thread-safe FPS calculation with configurable window.

    Example:
        >>> fps_counter = FPSCounter(window_size=30)
        >>>
        >>> while True:
        ...     frame = capture.read()
        ...     fps_counter.tick()
        ...     print(f"FPS: {fps_counter.fps:.1f}")
    """

    def __init__(self, window_size: int = 30):
        """Initialize FPS counter.

        Args:
            window_size: Number of frames for FPS calculation
        """
        self.window_size = window_size
        self._timestamps: Deque[float] = deque(maxlen=window_size)
        self._lock = threading.Lock()
        self._frame_count = 0

    def tick(self) -> None:
        """Record a frame timestamp."""
        with self._lock:
            self._timestamps.append(time.time())
            self._frame_count += 1

    @property
    def fps(self) -> float:
        """Calculate current FPS.

        Returns:
            Current frames per second
        """
        with self._lock:
            if len(self._timestamps) < 2:
                return 0.0

            time_span = self._timestamps[-1] - self._timestamps[0]
            if time_span <= 0:
                return 0.0

            return (len(self._timestamps) - 1) / time_span

    @property
    def frame_count(self) -> int:
        """Get total frame count."""
        return self._frame_count

    def reset(self) -> None:
        """Reset the counter."""
        with self._lock:
            self._timestamps.clear()
            self._frame_count = 0


class LatencyTracker:
    """
    Track inference latency with percentiles.

    Thread-safe latency tracking with statistical analysis.

    Example:
        >>> tracker = LatencyTracker(window_size=100)
        >>>
        >>> start = time.time()
        >>> result = model.predict(image)
        >>> latency = (time.time() - start) * 1000  # ms
        >>> tracker.record(latency)
        >>>
        >>> stats = tracker.get_stats()
        >>> print(f"P95 latency: {stats['p95']:.1f}ms")
    """

    def __init__(self, window_size: int = 100):
        """Initialize latency tracker.

        Args:
            window_size: Number of samples to keep
        """
        self.window_size = window_size
        self._latencies: Deque[float] = deque(maxlen=window_size)
        self._lock = threading.Lock()

    def record(self, latency_ms: float) -> None:
        """Record a latency measurement.

        Args:
            latency_ms: Latency in milliseconds
        """
        with self._lock:
            self._latencies.append(latency_ms)

    def get_percentile(self, p: float) -> float:
        """Get latency at percentile p (0-100).

        Args:
            p: Percentile (0-100)

        Returns:
            Latency value at percentile
        """
        with self._lock:
            if not self._latencies:
                return 0.0
            sorted_lat = sorted(self._latencies)
            idx = int(len(sorted_lat) * p / 100)
            return sorted_lat[min(idx, len(sorted_lat) - 1)]

    def get_stats(self) -> Dict[str, float]:
        """Get latency statistics.

        Returns:
            Dictionary with mean, p50, p95, p99 latencies
        """
        with self._lock:
            if not self._latencies:
                return {"mean": 0, "p50": 0, "p95": 0, "p99": 0, "min": 0, "max": 0}

            sorted_lat = sorted(self._latencies)
            n = len(sorted_lat)

            return {
                "mean": round(statistics.mean(self._latencies), 2),
                "min": round(min(self._latencies), 2),
                "max": round(max(self._latencies), 2),
                "p50": round(sorted_lat[n // 2], 2),
                "p95": round(sorted_lat[int(n * 0.95)], 2),
                "p99": round(sorted_lat[int(n * 0.99)], 2),
                "count": n
            }

    @property
    def mean(self) -> float:
        """Get mean latency."""
        with self._lock:
            if not self._latencies:
                return 0.0
            return statistics.mean(self._latencies)

    def reset(self) -> None:
        """Reset the tracker."""
        with self._lock:
            self._latencies.clear()


class GPUMonitor:
    """
    GPU monitoring for NVIDIA GPUs.

    Supports both desktop GPUs (nvidia-smi) and Jetson (tegrastats).

    Example:
        >>> monitor = GPUMonitor()
        >>>
        >>> # Get GPU stats
        >>> stats = monitor.get_stats()
        >>> print(f"GPU Usage: {stats['utilization']}%")
        >>> print(f"Memory: {stats['memory_used_mb']}MB / {stats['memory_total_mb']}MB")
    """

    def __init__(self, device_id: int = 0):
        """Initialize GPU monitor.

        Args:
            device_id: GPU device ID
        """
        self.device_id = device_id
        self._is_jetson = self._detect_jetson()
        self._pynvml_available = False

        # Try to initialize pynvml
        try:
            import pynvml
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)
            self._pynvml_available = True
        except Exception:
            logger.warning(
                "pynvml not available. GPU monitoring limited. "
                "Install with: pip install pynvml"
            )

    def _detect_jetson(self) -> bool:
        """Detect if running on Jetson."""
        try:
            with open("/etc/nv_tegra_release", "r") as f:
                return True
        except FileNotFoundError:
            return False

    def get_stats(self) -> Dict[str, Any]:
        """Get GPU statistics.

        Returns:
            Dictionary with GPU stats
        """
        if self._pynvml_available:
            return self._get_stats_pynvml()
        elif self._is_jetson:
            return self._get_stats_jetson()
        else:
            return self._get_stats_fallback()

    def _get_stats_pynvml(self) -> Dict[str, Any]:
        """Get stats using pynvml."""
        try:
            import pynvml

            # Memory info
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            memory_total = mem_info.total / (1024 ** 2)  # MB
            memory_used = mem_info.used / (1024 ** 2)
            memory_free = mem_info.free / (1024 ** 2)

            # Utilization
            util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
            gpu_util = util.gpu
            mem_util = util.memory

            # Temperature
            temp = pynvml.nvmlDeviceGetTemperature(
                self._handle,
                pynvml.NVML_TEMPERATURE_GPU
            )

            # Power
            try:
                power = pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000  # W
            except pynvml.NVMLError:
                power = 0

            return {
                "device_id": self.device_id,
                "memory_total_mb": round(memory_total, 1),
                "memory_used_mb": round(memory_used, 1),
                "memory_free_mb": round(memory_free, 1),
                "memory_percent": round(memory_used / memory_total * 100, 1),
                "utilization": gpu_util,
                "memory_utilization": mem_util,
                "temperature_c": temp,
                "power_w": round(power, 1),
                "is_jetson": self._is_jetson
            }
        except Exception as e:
            logger.error(f"Error getting GPU stats: {e}")
            return self._get_stats_fallback()

    def _get_stats_jetson(self) -> Dict[str, Any]:
        """Get stats for Jetson using tegrastats."""
        # For Jetson, we can use jtop if available
        try:
            from jtop import jtop

            with jtop() as jetson:
                stats = jetson.stats

                return {
                    "device_id": 0,
                    "memory_total_mb": stats.get("RAM", {}).get("tot", 0),
                    "memory_used_mb": stats.get("RAM", {}).get("use", 0),
                    "memory_free_mb": stats.get("RAM", {}).get("free", 0),
                    "utilization": stats.get("GPU", 0),
                    "temperature_c": stats.get("Temp", {}).get("GPU", 0),
                    "power_w": stats.get("Power", {}).get("tot", 0) / 1000,
                    "is_jetson": True
                }
        except ImportError:
            logger.warning("jtop not available. Install with: pip install jetson-stats")
            return self._get_stats_fallback()
        except Exception as e:
            logger.error(f"Error getting Jetson stats: {e}")
            return self._get_stats_fallback()

    def _get_stats_fallback(self) -> Dict[str, Any]:
        """Fallback stats when monitoring unavailable."""
        return {
            "device_id": self.device_id,
            "memory_total_mb": 0,
            "memory_used_mb": 0,
            "memory_free_mb": 0,
            "utilization": 0,
            "temperature_c": 0,
            "power_w": 0,
            "is_jetson": self._is_jetson,
            "available": False
        }


class InferenceProfiler:
    """
    Profile inference pipeline timing.

    Detailed timing breakdown for preprocessing, inference, and postprocessing.

    Example:
        >>> profiler = InferenceProfiler()
        >>>
        >>> with profiler.profile("preprocess"):
        ...     preprocessed = preprocess(image)
        >>>
        >>> with profiler.profile("inference"):
        ...     outputs = model.infer(preprocessed)
        >>>
        >>> with profiler.profile("postprocess"):
        ...     results = postprocess(outputs)
        >>>
        >>> print(profiler.get_summary())
    """

    def __init__(self, window_size: int = 100):
        """Initialize profiler.

        Args:
            window_size: Number of samples to keep
        """
        self._trackers: Dict[str, LatencyTracker] = {}
        self.window_size = window_size
        self._lock = threading.Lock()

    def profile(self, name: str):
        """Context manager for profiling a code block.

        Args:
            name: Name for this profiling section
        """
        return _ProfileContext(self, name)

    def record(self, name: str, latency_ms: float) -> None:
        """Record a latency measurement.

        Args:
            name: Section name
            latency_ms: Latency in milliseconds
        """
        with self._lock:
            if name not in self._trackers:
                self._trackers[name] = LatencyTracker(self.window_size)
            self._trackers[name].record(latency_ms)

    def get_summary(self) -> Dict[str, Dict[str, float]]:
        """Get profiling summary.

        Returns:
            Dictionary with timing stats for each section
        """
        with self._lock:
            return {
                name: tracker.get_stats()
                for name, tracker in self._trackers.items()
            }

    def reset(self) -> None:
        """Reset all trackers."""
        with self._lock:
            for tracker in self._trackers.values():
                tracker.reset()


class _ProfileContext:
    """Context manager for profiling."""

    def __init__(self, profiler: InferenceProfiler, name: str):
        self.profiler = profiler
        self.name = name
        self.start_time = 0.0

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = (time.perf_counter() - self.start_time) * 1000  # ms
        self.profiler.record(self.name, elapsed)
