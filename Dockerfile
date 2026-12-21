ARG CUDA_VERSION="12.4.1"
ARG UV_VERSION="0.13.15"
FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-devel-ubuntu22.04

# UV_EXCLUDE_NEWER enforces a 3-day minimum package age to reduce supply
# chain risk; keep in sync with [tool.uv] exclude-newer in pyproject.toml.
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_NO_CACHE=1 \
    UV_EXCLUDE_NEWER="3 days"

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Install uv from the pinned official image
COPY --from=uv /uv /uvx /bin/

# Upgrade apt packages and install required dependencies
RUN apt update && \
    apt upgrade -y && \
    apt install -y \
      python3-dev \
      python3-pip \
      python3.10-venv \
      fonts-dejavu-core \
      rsync \
      git \
      jq \
      moreutils \
      aria2 \
      wget \
      curl \
      libglib2.0-0 \
      libsm6 \
      libgl1 \
      libxrender1 \
      libxext6 \
      ffmpeg \
      libgoogle-perftools-dev \
      procps && \
    apt-get autoremove -y && \
    rm -rf /var/lib/apt/lists/* && \
    apt-get clean -y

# Install the models
WORKDIR /workspace
RUN mkdir -p /workspace/models/ESRGAN && \
    cd /workspace/models/ESRGAN && \
    # Download the official Real-ESRGAN models
    wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth && \
    wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth && \
    wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth && \
    wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth && \
    wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth && \
    wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth && \
    wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth && \
    # Download additional ESRGAN models from Huggingface
    wget https://huggingface.co/snappic/upscalers/resolve/main/4x-UltraSharp.pth && \
    wget https://huggingface.co/snappic/upscalers/resolve/main/lollypop.pth && \
    # Download the GFPGAN models
    mkdir -p /workspace/models/GFPGAN && \
    wget -O /workspace/models/GFPGAN/GFPGANv1.3.pth https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth

# 1. Clone the worker repo
# 2. Install Python dependencies from the uv lockfile
# 3. Overlay the latest worker source
# 4. Create test_input.json file for test inference
# 5. Run test inference using handler.py to cache the models
ENV WORKER_BUILD_ENV="docker"
RUN git clone https://github.com/ashleykleynhans/runpod-worker-real-esrgan.git
COPY pyproject.toml uv.lock /workspace/runpod-worker-real-esrgan/
RUN cd runpod-worker-real-esrgan && \
    uv sync --frozen --no-dev
COPY handler.py upscaler.py /workspace/runpod-worker-real-esrgan/
COPY schemas /workspace/runpod-worker-real-esrgan/schemas/
RUN cd runpod-worker-real-esrgan && \
    .venv/bin/python create_test_json.py && \
    .venv/bin/python -u handler.py

# Docker container start script
COPY --chmod=755 start.sh /start.sh

# Start the container
ENTRYPOINT /start.sh
