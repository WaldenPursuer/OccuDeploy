# syntax=docker/dockerfile:1.6

# ---------------------------------------------------------------------------
# OccuDeploy Docker images
#
# - cpu-ci:   lint + golden generation (GitHub Actions / no GPU)
# - runtime:  CUDA 12.4 devel base for local GPU builds (needs --gpus all)
# ---------------------------------------------------------------------------

ARG CUDA_IMAGE=nvidia/cuda:12.4.1-devel-ubuntu22.04

FROM ubuntu:22.04 AS cpu-ci
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-pip python3-venv git cmake g++ \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
COPY requirements-ci.txt /tmp/requirements-ci.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements-ci.txt \
 && pip3 install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY . /workspace
CMD ["bash", "benchmarks/scripts/ci_host_unit.sh"]

FROM ${CUDA_IMAGE} AS runtime
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-pip git cmake ninja-build libjpeg-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
COPY . /workspace
# TensorRT / torch wheels and datasets are mounted or installed at runtime.
# Example:
#   docker build --target runtime -t occudeploy:runtime .
#   docker run --gpus all -v $PWD:/workspace -it occudeploy:runtime bash
CMD ["bash"]
