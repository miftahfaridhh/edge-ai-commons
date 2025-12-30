# Base Inference Image for Jetson Nano
# Target: Jetson Nano with JetPack 4.6.6 (L4T R32.7.1)
#
# Build on Jetson:
#   docker build -f docker/base-inference.Dockerfile -t edge-ai-commons:jetson .
#
# Run:
#   docker run --runtime nvidia --device /dev/video0 -it edge-ai-commons:jetson
#
# Note: TensorRT engines must be built on the target device (Jetson)
#       ONNX models from training server should be converted on Jetson

# JetPack 4.6.6 base image with TensorRT
# L4T R32.7.1 = JetPack 4.6.x
FROM nvcr.io/nvidia/l4t-tensorrt:r8.5.2-runtime

LABEL maintainer="miftahfaridhh"
LABEL description="Base inference image for Jetson Nano deployment"
LABEL org.opencontainers.image.source="https://github.com/miftahfaridhh/edge-ai-commons"
LABEL org.opencontainers.image.description="Edge AI Commons Base Inference Image for Jetson"
LABEL org.opencontainers.image.licenses="MIT"

# Environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

# Python settings
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PIP_NO_CACHE_DIR=1

# CUDA/TensorRT paths (already set in base image, but being explicit)
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:/usr/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH}

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    # Python
    python3-pip \
    python3-dev \
    # OpenCV dependencies
    libopencv-dev \
    python3-opencv \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    # Video/Camera support
    v4l-utils \
    libv4l-dev \
    gstreamer1.0-tools \
    gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad \
    gstreamer1.0-plugins-ugly \
    libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev \
    # Utilities
    wget \
    curl \
    git \
    htop \
    nano \
    # Database client
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN python3 -m pip install --upgrade pip setuptools wheel

# Install NumPy first (required by many packages)
RUN pip3 install numpy==1.19.5

# Install PyTorch for Jetson
# Note: Use NVIDIA's pre-built wheels for Jetson
# https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048
ARG TORCH_URL=https://developer.download.nvidia.com/compute/redist/jp/v461/pytorch/torch-1.11.0a0+17540c5c-cp36-cp36m-linux_aarch64.whl
RUN pip3 install --no-cache-dir ${TORCH_URL} || \
    pip3 install torch==1.11.0

# Install torchvision for Jetson
RUN pip3 install torchvision==0.12.0 || \
    pip3 install torchvision

# Install core dependencies (lightweight versions for Jetson)
RUN pip3 install \
    # Web framework
    fastapi==0.103.2 \
    uvicorn[standard]==0.23.2 \
    websockets==11.0.3 \
    python-multipart==0.0.6 \
    aiofiles==23.2.1 \
    # Database
    sqlalchemy==2.0.23 \
    asyncpg==0.29.0 \
    aiosqlite==0.19.0 \
    # Image processing
    Pillow==10.1.0 \
    # Utilities
    pyyaml==6.0.1 \
    python-dotenv==1.0.0 \
    pydantic==2.5.2 \
    httpx==0.25.2

# Install ONNX Runtime for aarch64 (Jetson)
# Note: Use NVIDIA's optimized build or build from source
RUN pip3 install onnxruntime-gpu || \
    pip3 install onnxruntime

# Install PyCUDA for TensorRT Python API
RUN pip3 install pycuda

# Install jtop for Jetson monitoring
RUN pip3 install jetson-stats

# Create application directory
WORKDIR /app

# Create directories
RUN mkdir -p /app/models \
    /app/data \
    /app/logs \
    /app/static

# Create non-root user for security
RUN useradd -m -s /bin/bash edgeai && \
    chown -R edgeai:edgeai /app
# Note: Running as root for now due to GPU access requirements
# USER edgeai

# Health check endpoint
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Expose API port
EXPOSE 8000

# Default command
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
