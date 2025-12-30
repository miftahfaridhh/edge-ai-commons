# Edge AI Commons

Shared Python library and React components for Edge AI projects. Designed for deployment on NVIDIA Jetson devices with TensorRT optimization.

## Features

- **TensorRT Inference Engine**: Optimized inference wrapper for TensorRT models
- **Video Capture**: Async video capture with support for webcams, RTSP, and CSI cameras
- **WebSocket Streaming**: Real-time video and data streaming
- **Metrics Collection**: FPS, latency, GPU monitoring for both desktop and Jetson
- **FastAPI Base Application**: Pre-configured FastAPI app with CORS, health checks
- **React Components**: Ready-to-use UI components for Edge AI dashboards
- **Docker Support**: Base images for training (CUDA) and inference (Jetson)

## Installation

### Python Package

```bash
# Basic installation
pip install edge-ai-commons

# With inference support (TensorRT, ONNX)
pip install edge-ai-commons[inference]

# With API support (FastAPI, WebSocket)
pip install edge-ai-commons[api]

# With database support (SQLAlchemy, asyncpg)
pip install edge-ai-commons[database]

# With metrics support (GPU monitoring)
pip install edge-ai-commons[metrics]

# Full installation
pip install edge-ai-commons[inference,api,database,metrics]

# Development
pip install edge-ai-commons[dev]
```

### From Source

```bash
git clone https://github.com/yourusername/edge-ai-commons.git
cd edge-ai-commons
pip install -e ".[dev]"
```

## Quick Start

### TensorRT Inference

```python
from edge_ai_commons.inference import BaseTensorRTEngine, TensorRTConfig

class YOLODetector(BaseTensorRTEngine):
    def preprocess(self, image):
        # Resize and normalize
        resized = cv2.resize(image, (640, 640))
        blob = resized.astype(np.float32) / 255.0
        return blob.transpose(2, 0, 1)[np.newaxis, ...]

    def postprocess(self, outputs, original_shape):
        # Parse YOLO outputs
        return self.parse_detections(outputs, original_shape)

# Initialize
config = TensorRTConfig(
    engine_path="yolov8n.engine",
    input_shape=(1, 3, 640, 640),
    precision="fp16"
)
detector = YOLODetector(config)

# Run inference
detections = detector.infer(image)
```

### Video Capture

```python
from edge_ai_commons.video import VideoCapture, CameraConfig

# Webcam
config = CameraConfig(source=0, width=640, height=480, fps=30)
capture = VideoCapture(config)

async with capture:
    async for frame in capture:
        # Process frame
        detections = detector.infer(frame)
```

### WebSocket Streaming

```python
from edge_ai_commons.api import create_base_app, WebSocketManager

app = create_base_app(title="My Edge AI App")
ws_manager = WebSocketManager()

@app.websocket("/ws/stream")
async def stream_endpoint(websocket):
    await ws_manager.connect(websocket)
    try:
        while True:
            frame = await capture.read()
            detections = detector.infer(frame)
            await ws_manager.send_binary(websocket, encode_image(frame))
            await ws_manager.send_json(websocket, {"detections": detections})
    finally:
        ws_manager.disconnect(websocket)
```

### Metrics Collection

```python
from edge_ai_commons.metrics import MetricsCollector, FPSCounter

collector = MetricsCollector()
fps_counter = FPSCounter()

# In your processing loop
fps_counter.update()
collector.record("inference_time", inference_time)

# Get metrics
metrics = collector.get_summary()
print(f"FPS: {fps_counter.get_fps():.1f}")
print(f"Latency: {metrics['inference_time']['mean']:.1f}ms")
```

## React Components

### Installation

```bash
cd frontend
npm install
```

### Usage

```tsx
import { VideoPlayer, BoundingBoxOverlay, MetricsCard } from '@edge-ai/commons-ui'

function App() {
  const { frameUrl, detections, fps } = useVideoStream({
    url: 'ws://localhost:8000/ws/stream'
  })

  return (
    <div>
      <VideoPlayer src={frameUrl} type="websocket">
        <BoundingBoxOverlay
          detections={detections}
          imageWidth={640}
          imageHeight={480}
        />
      </VideoPlayer>

      <MetricsCard
        metrics={{ fps, latency: 25, gpuUsage: 45 }}
        showChart
      />
    </div>
  )
}
```

### Available Components

| Component | Description |
|-----------|-------------|
| `VideoPlayer` | Video stream player with WebSocket/MJPEG support |
| `BoundingBoxOverlay` | SVG overlay for detection boxes |
| `MetricsCard` | Performance metrics display |
| `DataTable` | Sortable, paginated data table |
| `StatusBadge` | Status indicator badge |
| `LoadingSpinner` | Loading indicator |

### Available Hooks

| Hook | Description |
|------|-------------|
| `useWebSocket` | WebSocket connection management |
| `useVideoStream` | Video stream with frame and detection handling |
| `useMetrics` | Metrics polling and history |

## Docker

### Training Image (Server with GPU)

```bash
# Build
docker build -f docker/base-training.Dockerfile -t edge-ai-commons:training .

# Run
docker run --gpus all -it edge-ai-commons:training
```

### Inference Image (Jetson Nano)

```bash
# Build on Jetson
docker build -f docker/base-inference.Dockerfile -t edge-ai-commons:jetson .

# Run
docker run --runtime nvidia --device /dev/video0 -p 8000:8000 edge-ai-commons:jetson
```

### Docker Compose (Development)

```bash
docker-compose -f docker/docker-compose.yml up -d
```

## TensorRT Workflow

TensorRT engines are **device-specific** and must be built on the target device:

```
Training Server (RTX 5090)          Jetson Nano
┌─────────────────────┐            ┌─────────────────────┐
│ 1. Train Model      │            │                     │
│    (PyTorch)        │            │                     │
├─────────────────────┤            │                     │
│ 2. Export ONNX      │──────────▶│ 3. Build TensorRT   │
│    model.onnx       │  (rsync)   │    model.engine     │
└─────────────────────┘            ├─────────────────────┤
                                   │ 4. Run Inference    │
                                   └─────────────────────┘
```

### Convert ONNX to TensorRT

```bash
# On Jetson Nano
trtexec --onnx=model.onnx --saveEngine=model.engine --fp16 --workspace=2048
```

Or using Python:

```python
from edge_ai_commons.inference import TensorRTEngineBuilder

builder = TensorRTEngineBuilder()
builder.build_engine(
    onnx_path="model.onnx",
    engine_path="model.engine",
    fp16=True,
    max_batch_size=1
)
```

## Project Structure

```
edge-ai-commons/
├── src/edge_ai_commons/
│   ├── inference/           # TensorRT, ONNX inference
│   │   ├── tensorrt_engine.py
│   │   └── base_predictor.py
│   ├── video/               # Video capture & streaming
│   │   ├── capture.py
│   │   ├── stream.py
│   │   └── transforms.py
│   ├── api/                 # FastAPI utilities
│   │   ├── base_app.py
│   │   └── websocket_manager.py
│   ├── metrics/             # Performance monitoring
│   │   └── collector.py
│   ├── database/            # SQLAlchemy utilities
│   │   └── base.py
│   └── utils/               # Common utilities
│       ├── bbox.py
│       └── image.py
├── frontend/                # React components
│   └── src/
│       ├── components/
│       └── hooks/
├── docker/
│   ├── base-training.Dockerfile
│   ├── base-inference.Dockerfile
│   └── docker-compose.yml
├── pyproject.toml
├── Makefile
└── README.md
```

## Development

```bash
# Install dev dependencies
make dev

# Run tests
make test

# Format code
make format

# Lint
make lint
```

## Related Projects

- [edge-ai-object-detection](https://github.com/yourusername/edge-ai-object-detection) - YOLOv8 object detection
- [edge-ai-attendance](https://github.com/yourusername/edge-ai-attendance) - Face recognition attendance system
- [edge-ai-alpr](https://github.com/yourusername/edge-ai-alpr) - License plate recognition

## Requirements

### Python
- Python 3.8+
- CUDA 10.2+ (for GPU support)
- TensorRT 8.x (for Jetson)

### Jetson Nano
- JetPack 4.6.x
- TensorRT 8.2
- CUDA 10.2
- cuDNN 8.2

## License

MIT License - See [LICENSE](LICENSE) for details.
