FROM node:20.20.2-bookworm-slim AS node_runtime

FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime@sha256:417bd75df6365104c283ea4c1651fb3530d9eb5a4c2fafa51943cff2a94e6385

ARG PUPPETEER_CHROME_VERSION=146.0.7680.153

# =========================
# ENV
# =========================
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;10.0;12.0" \
    CUDA_HOME=/usr/local/cuda-12.8 \
    PATH=/usr/local/cuda-12.8/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:/usr/lib64:$LD_LIBRARY_PATH \
    OPENCV_IO_ENABLE_OPENEXR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    CUBLAS_WORKSPACE_CONFIG=:4096:8

# =========================
# Base system + tools
# =========================
RUN apt-get update && apt-get install -y \
    software-properties-common \
    wget \
    gnupg \
    curl \
    && add-apt-repository ppa:deadsnakes/ppa -y \
    && apt-get update

# =========================
# CUDA keyring
# =========================
RUN wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb \
    && dpkg -i cuda-keyring_1.1-1_all.deb \
    && rm cuda-keyring_1.1-1_all.deb

# =========================
# System dependencies
# =========================
RUN apt-get update && apt-get install -y \
    unzip git build-essential cmake ninja-build \
    python3.11 python3.11-dev python3.11-venv \
    python3-pip python3-wheel \
    libjpeg-dev libpng-dev \
    libgl1 libegl1 libgles2 libglvnd0 libosmesa6 \
    libglib2.0-0 libsm6 libxext6 libxrender-dev libxrender1 \
    libgomp1 bash \
    libpango-1.0-0 libpangocairo-1.0-0 libcairo2 \
    libatk1.0-0 libatk-bridge2.0-0 libcups2 libdrm2 \
    libxkbcommon0 libxcomposite1 libxdamage1 libxfixes3 \
    libxrandr2 libgbm1 libasound2 libnspr4 libnss3 \
    cuda-toolkit-12-8 cuda-nvcc-12-8 cuda-libraries-dev-12-8 cuda-nvtx-12-8 \
    && rm -rf /var/lib/apt/lists/*

# =========================
# Node.js toolchain (pinned)
# =========================
COPY --from=node_runtime /usr/local/bin/node /usr/local/bin/node
COPY --from=node_runtime /usr/local/bin/npm /usr/local/bin/npm
COPY --from=node_runtime /usr/local/bin/npx /usr/local/bin/npx
COPY --from=node_runtime /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -sf /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -sf /usr/local/lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx

# =========================
# Python 3.11 default
# =========================
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 120 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 120

# =========================
# Python deps (cache-friendly)
# =========================
COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# =========================
# Workspace
# =========================
WORKDIR /workspace

COPY pipeline_service /workspace
COPY configuration.yaml /workspace/configuration.yaml
RUN mkdir -p /opt/404-gen/warmup
COPY chair.jpg /opt/404-gen/warmup/chair.jpg


WORKDIR /workspace/modules/render_service
RUN npm ci --omit=dev
RUN npx puppeteer browsers install chrome@${PUPPETEER_CHROME_VERSION}

# Vendored 404-subnet validator (used by PCG pipeline subprocess).
WORKDIR /workspace/validator
RUN npm ci --omit=dev

# =========================
# Entrypoint
# =========================
WORKDIR /workspace
RUN chmod +x run.sh

EXPOSE 10006
CMD ["./run.sh"]
