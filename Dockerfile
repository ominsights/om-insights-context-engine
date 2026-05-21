# syntax=docker/dockerfile:1.7
FROM python:3.11-slim
ARG OMINSIGHTS_SHARED_VERSION=0.6.6
ARG UV_VERSION=0.6.16

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN pip install --no-cache-dir "uv==${UV_VERSION}"

COPY om-insights-context-engine/pyproject.toml om-insights-context-engine/uv.lock /app/om-insights-context-engine/

WORKDIR /app/om-insights-context-engine

RUN --mount=type=secret,id=pip_index_url,required=false \
    if [ -f /run/secrets/pip_index_url ]; then export PIP_INDEX_URL="$(cat /run/secrets/pip_index_url)"; fi \
    && uv export --frozen --no-dev --no-hashes --no-emit-project --no-emit-package ominsights-shared --output-file /tmp/runtime-requirements.txt \
    && pip install --no-cache-dir "ominsights-shared==${OMINSIGHTS_SHARED_VERSION}" \
    && pip install --no-cache-dir -r /tmp/runtime-requirements.txt

COPY om-insights-context-engine /app/om-insights-context-engine

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ping', timeout=3)"

CMD ["uvicorn", "context_engine.app:app", "--host", "0.0.0.0", "--port", "8000"]
