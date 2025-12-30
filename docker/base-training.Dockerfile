# Base Training Image for Edge AI Commons
# Target: Training server with RTX 5090 (CUDA 13.0)
#
# Build:
#   docker build -f docker/base-training.Dockerfile -t edge-ai-commons:training .
#
# Run:
#   docker run --gpus all -it edge-ai-commons:training

ARG CUDA_VERSION=12.4.1
ARG UBUNTU_VERSION=22.04

FROM nvidia/cuda:${CUDA_VERSION}-cudnn-devel-ubuntu${UBUNTU_VERSION}

LABEL maintainer="miftahfaridhh"
LABEL description="Base training image for Edge AI projects"
LABEL org.opencontainers.image.source="https://github.com/miftahfaridhh/edge-ai-commons"
LABEL org.opencontainers.image.description="Edge AI Commons Base Training Image"
LABEL org.opencontainers.image.licenses="MIT"

# Prevent interactive prompts during build
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

# CUDA environment
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}

# Python settings
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PIP_NO_CACHE_DIR=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    # Build essentials
    build-essential \
    cmake \
    ninja-build \
    pkg-config \
    # Python
    python3.10 \
    python3.10-dev \
    python3.10-venv \
    python3-pip \
    # OpenCV dependencies
    libopencv-dev \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1-mesa-glx \
    # Image/Video codecs
    libjpeg-dev \
    libpng-dev \
    libtiff-dev \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libv4l-dev \
    libxvidcore-dev \
    libx264-dev \
    # Utilities
    git \
    wget \
    curl \
    unzip \
    htop \
    vim \
    # Networking
    libssl-dev \
    libffi-dev \
    # Database client
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.10 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1

# Upgrade pip
RUN python -m pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA support
# Note: Adjust version based on CUDA compatibility
RUN pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Install TensorRT
# Note: TensorRT version should match CUDA version
RUN pip install tensorrt

# Install ML/DL frameworks
RUN pip install \
    # Ultralytics (YOLOv8)
    ultralytics \
    # ONNX ecosystem
    onnx \
    onnxruntime-gpu \
    onnxsim \
    # Computer vision
    opencv-python-headless \
    albumentations \
    # Metrics and visualization
    matplotlib \
    seaborn \
    tensorboard \
    wandb \
    # Data processing
    numpy \
    pandas \
    scipy \
    scikit-learn \
    # Utilities
    tqdm \
    pyyaml \
    python-dotenv

# Install face recognition dependencies
RUN pip install \
    insightface \
    onnx2torch

# Install OCR dependencies (for ALPR)
RUN pip install \
    paddlepaddle-gpu \
    paddleocr

# Install web framework dependencies (for testing)
RUN pip install \
    fastapi \
    uvicorn[standard] \
    websockets \
    python-multipart \
    httpx \
    aiofiles

# Install database dependencies
RUN pip install \
    sqlalchemy[asyncio] \
    asyncpg \
    alembic

# Install development tools
RUN pip install \
    pytest \
    pytest-asyncio \
    pytest-cov \
    black \
    ruff \
    mypy

# Create workspace directory
WORKDIR /workspace

# Create directories for models and data
RUN mkdir -p /workspace/models \
    /workspace/data \
    /workspace/outputs \
    /workspace/logs

# Default command
CMD ["/bin/bash"]
