FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.12.21 /uv /usr/local/bin/uv

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       ca-certificates chromium fonts-dejavu-core git libreoffice-writer \
       libreoffice-impress tesseract-ocr \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 scientist

# Chromium's nested sandbox needs privileges unavailable in an ordinary container.
RUN git config --system --add safe.directory /workspace/ai-scientist-d-mtec \
    && printf '%s\n' '#!/bin/sh' 'exec /usr/bin/chromium --no-sandbox "$@"' \
    > /usr/local/bin/chromium && chmod 755 /usr/local/bin/chromium

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /opt/app
ARG RAG_EXTRA=harness
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --extra test --extra toolkit --extra harness --extra "$RAG_EXTRA" --no-install-project
COPY src/ src/
RUN uv sync --locked --no-dev --extra test --extra toolkit --extra harness --extra "$RAG_EXTRA" --no-editable \
    && mkdir -p /workspace/ai-scientist-d-mtec \
    && chown scientist:scientist /workspace/ai-scientist-d-mtec

USER scientist
WORKDIR /workspace/ai-scientist-d-mtec
CMD ["python", "-m", "ai_scientist", "--help"]
