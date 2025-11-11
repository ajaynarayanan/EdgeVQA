# EdgeVQA — base dev/training image
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ARG PYTHON_VERSION=3.10
ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /workspace

# system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip python3-venv python3-distutils \
    git wget curl unzip ffmpeg libgl1 ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# alias python
RUN ln -sf /usr/bin/python3 /usr/bin/python && python -V

# (optional) separate venv
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

# torch/torchvision for CUDA 12.1
RUN pip install --upgrade pip
RUN pip install --index-url https://download.pytorch.org/whl/cu121 \
    torch torchvision torchaudio

# cache dirs
ENV HF_HOME=/workspace/hf_cache \
    TRANSFORMERS_CACHE=/workspace/hf_cache \
    HF_DATASETS_CACHE=/workspace/hf_cache

# copy requirement spec and install
COPY requirements.txt /workspace/requirements.txt
RUN pip install -r requirements.txt

# copy the rest of the repo (devcontainers usually bind-mount, but this helps docker-only flows)
COPY . /workspace

# default shell
SHELL ["/bin/bash", "-lc"]
