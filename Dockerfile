# syntax=docker/dockerfile:1.7
FROM python:3.11-slim
ARG OMINSIGHTS_SHARED_VERSION=0.6.2

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY om-insights-context-engine /app/om-insights-context-engine

WORKDIR /app/om-insights-context-engine

RUN --mount=type=secret,id=pip_index_url,required=false \
    if [ -f /run/secrets/pip_index_url ]; then export PIP_INDEX_URL="$(cat /run/secrets/pip_index_url)"; fi \
    && grep -Ev '^\s*($|#|ominsights-shared==|-e ../ominsights-shared|pytest|pytest-asyncio|pytest-cov|hypothesis|fakeredis|uv==|pip==|setuptools==|wheel==|sentence-transformers|asyncio>=)' \
    requirements.txt > /tmp/runtime-requirements.txt \
    && pip install --no-cache-dir "ominsights-shared==${OMINSIGHTS_SHARED_VERSION}" \
    && pip install --no-cache-dir -r /tmp/runtime-requirements.txt \
    # Remove torch/nvidia — CE uses Bedrock, not local GPU inference
    && pip uninstall -y torch torchvision torchaudio 2>/dev/null || true

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ping', timeout=3)"

CMD ["uvicorn", "context_engine.app:app", "--host", "0.0.0.0", "--port", "8000"]
