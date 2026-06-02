# =============================================================================
# docker/Dockerfile
# Almería greenhouse benchmark — training image
#
# Base: PyTorch's official 2.5.1 image with CUDA 12.1 and cuDNN 9, all
# version-matched and tested together by the PyTorch team. This eliminates
# the cuDNN-initialisation issue we hit with the prior nvidia/cuda base
# (where torch's bundled cuDNN clashed with the base image's system cuDNN).
#
# The image ships Python 3.11 via Miniconda at /opt/conda, with torch +
# torchvision pre-installed and properly linked to CUDA + cuDNN.
#
# Strategy:
#   1. Install OS-level dependencies (GDAL etc.) on top of the base.
#   2. Install uv for reproducible Python dep management.
#   3. uv pip install --system the project's pyproject.toml dependencies
#      into the base image's Python, EXCLUDING torch/torchvision (already
#      present at the right versions) so we don't override the matched build.
#
# The project source is mounted at /workspace/src by docker-compose at
# runtime; PYTHONPATH=/workspace/src makes `import almeria` work without
# installing the project into the image.
# =============================================================================

FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive

# ----------------------------------------------------------------------------
# OS-level dependencies (GDAL stack for rasterio, plus general build tools).
# Most of what we need is already in the base; we add the GDAL family and
# a couple of shared-object packages used by Pillow / OpenCV transitives.
# ----------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        build-essential \
        gdal-bin \
        libgdal-dev \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# ----------------------------------------------------------------------------
# CUDA library discovery
# ----------------------------------------------------------------------------
# Critical: explicitly add the CUDA library directories to LD_LIBRARY_PATH so
# the dynamic linker can find libcuda.so / libcudnn.so etc. at runtime.
# Without this, cuDNN initialisation can fail with CUDNN_STATUS_NOT_INITIALIZED
# even when torch + cuDNN versions are matched. This is the lesson from the
# sibling Quaternion project which trains cleanly on similar hardware.
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/lib:/opt/conda/lib:${LD_LIBRARY_PATH}

# ----------------------------------------------------------------------------
# uv for Python dep management
# ----------------------------------------------------------------------------
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

# ----------------------------------------------------------------------------
# Project Python dependencies
# ----------------------------------------------------------------------------
# Installed on top of the base image's Python 3.11 environment, which
# already has torch 2.5.1 + torchvision 0.20.1 + matching CUDA 12.1
# runtime + cuDNN 9 wired in. We deliberately EXCLUDE torch / torchvision
# from the uv export so this layer doesn't replace the matched build.
WORKDIR /workspace

COPY pyproject.toml uv.lock ./

RUN uv export --frozen --no-hashes --no-dev --no-emit-project \
        --no-emit-package torch \
        --no-emit-package torchvision \
        > /tmp/requirements.txt \
    && uv pip install --system --no-cache --no-deps -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

# ----------------------------------------------------------------------------
# Build-time smoke check — verifies torch + cuDNN both import. The CUDA
# *runtime* check requires GPU access, which Docker build doesn't have;
# `make gpu-check` after build is the runtime-side verification.
# ----------------------------------------------------------------------------
RUN python -c "import torch; \
    print('python      :', __import__('sys').version.split()[0]); \
    print('torch       :', torch.__version__, ' cuda_build:', torch.version.cuda); \
    print('cudnn       :', torch.backends.cudnn.version()); \
    print('cudnn linked:', torch.backends.cudnn.is_available())"

ENV PYTHONUNBUFFERED=1

CMD ["bash"]
