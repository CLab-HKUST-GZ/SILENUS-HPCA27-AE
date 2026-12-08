ARG CUDA_BUILD_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu22.04
FROM $CUDA_BUILD_IMAGE AS build-tools

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG MINIFORGE_VERSION=25.11.0-1
ARG MINIFORGE_SHA256=be1bad9d4e67a8753eb76fb4940e9a08036786675c7adf060627e55791bf110d
ARG MAX_JOBS=4
ENV DEBIAN_FRONTEND=noninteractive \
    CONDA_PKGS_DIRS=/tmp/conda-pkgs \
    CUDA_HOME=/usr/local/cuda \
    AE_ENV_DIR=/opt/silenus/env \
    AE_BUILD_MINFERENCE=1 \
    TORCH_CUDA_ARCH_LIST="8.0+PTX;8.6;8.9;9.0;10.0;12.0" \
    FLASH_ATTN_CUDA_ARCHS="80;90;100;120" \
    NVCC_THREADS=2 \
    MAX_JOBS=$MAX_JOBS \
    PIP_NO_CACHE_DIR=1

RUN sed -i 's|http://|https://|g' /etc/apt/sources.list && apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl git libglib2.0-0 libgl1 && \
    rm -rf /var/lib/apt/lists/*
RUN tag="$MINIFORGE_VERSION"; \
    file="Miniforge3-$tag-Linux-x86_64.sh"; \
    url="https://github.com/conda-forge/miniforge/releases/download/$tag"; \
    cd /tmp && curl -fLSs --retry 3 -O "$url/$file" && \
    printf '%s  %s\n' "$MINIFORGE_SHA256" "$file" | sha256sum -c - && \
    bash "$file" -b -p /opt/conda && rm "$file"

ENV PATH=/opt/conda/bin:$PATH
WORKDIR /build
FROM build-tools AS build
COPY . .
RUN if [ -f .native-wheels/wheel.sha256 ]; then (cd .native-wheels && sha256sum -c wheel.sha256) && export AE_NATIVE_WHEELS=/build/.native-wheels; fi && AE_INDEX_MODE=source bash setup.sh conda && conda clean --all --yes

FROM nvidia/cuda:12.8.1-base-ubuntu22.04

LABEL org.opencontainers.image.source="https://github.com/guojy18/SILENUS-HPCA2027" \
      org.opencontainers.image.title="SILENUS artifact environment"
ENV DEBIAN_FRONTEND=noninteractive \
    AE_ENV_DIR=/opt/silenus/env \
    PYTHON_CPU=/opt/silenus/env/gpu/bin/python \
    PYTHON_GPU=/opt/silenus/env/gpu/bin/python \
    PYTHON_QWEN35=/opt/silenus/env/qwen35/bin/python \
    LOGNAME=silenus \
    TORCHINDUCTOR_CACHE_DIR=/tmp/silenus-inductor \
    PYTHONNOUSERSITE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH=/opt/silenus/env/gpu/bin:$PATH
RUN sed -i 's|http://|https://|g' /etc/apt/sources.list && apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates gcc g++ make libglib2.0-0 libgl1 libgomp1 && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/silenus/env/gpu /opt/silenus/env/gpu
COPY --from=build /opt/silenus/env/qwen35 /opt/silenus/env/qwen35
COPY simulator/native/check.py /opt/silenus/check.py
RUN "$PYTHON_GPU" /opt/silenus/check.py inference && "$PYTHON_QWEN35" /opt/silenus/check.py qwen35
WORKDIR /artifact
CMD ["/bin/bash"]

