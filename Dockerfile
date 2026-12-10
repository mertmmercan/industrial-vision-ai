# syntax=docker/dockerfile:1
# CPU image (PatchCore via OpenVINO + VLM on CPU). For a CUDA build, start from an
# nvidia/cuda runtime image and install the matching torch wheel instead.
# Pin the base image by digest in production: python:3.12-slim@sha256:<digest>
FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    USE_HUB_KERNELS=NO \
    HF_HOME=/home/app/.cache/huggingface

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && apt-get upgrade -y \
 && rm -rf /var/lib/apt/lists/*

# Unprivileged user with a fixed UID; the app never runs as root.
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --create-home --home-dir /home/app app

WORKDIR /app

COPY requirements-app.txt requirements-ml.txt requirements.txt ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.10" "torchvision>=0.25" \
 && pip install -r requirements.txt

# Code and config only: datasets, models, data and secrets are excluded via .dockerignore.
COPY --chown=root:root src ./src
COPY --chown=root:root api ./api
COPY --chown=root:root dashboard ./dashboard
COPY --chown=root:root configs ./configs
COPY --chown=root:root .streamlit ./.streamlit

RUN mkdir -p /app/data/inspections /app/models /home/app/.cache/huggingface \
 && chown -R app:app /app/data /home/app/.cache

USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", \
     "--no-server-header", "--no-access-log", "--timeout-keep-alive", "5", "--limit-concurrency", "64"]
