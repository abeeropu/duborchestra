# DubOrchestra — GPU container (CUDA 12.4 runtime, Python 3.10, ffmpeg)
#
# Build:  docker build -t duborchestra:latest .
# Run:    docker run --gpus all -p 7860:7860 -v ${PWD}/work:/work -v hf_cache:/models \
#                 -e HF_TOKEN=hf_xxx duborchestra:latest
# Then open http://127.0.0.1:7860
#
# First start downloads the models (~12-15 GB) into the /models volume (HF cache).

FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models \
    WORKDIR=/work

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-pip ffmpeg git curl ca-certificates \
        fontconfig fonts-dejavu-core fonts-noto-core \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install -U pip wheel

WORKDIR /app
COPY pyproject.toml README.md LICENSE config.example.yaml ./
COPY duborchestra ./duborchestra
COPY scripts ./scripts

# stage backends (llama-cpp-python is installed separately below with CUDA enabled)
RUN pip install -e ".[asr,diarize,tts,draft,shots,ui]"
RUN CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python

# workdir override so outputs land in the mounted /work volume
RUN sed -i 's#^workdir:.*#workdir: /work#' config.example.yaml

VOLUME ["/models", "/work"]
EXPOSE 7860

ENTRYPOINT ["duborchestra"]
CMD ["ui", "--config", "/app/config.example.yaml", "--port", "7860"]
