# --- Stage 1: Builder  ---
FROM python:3.11-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /uvx /bin/

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# Install third-party dependencies first for better layer caching
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Copy source and install the project package cleanly into /app/.venv
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable


# --- Stage 2: Runtime ---
FROM python:3.11-slim AS runtime

WORKDIR /app

# Create non-root user and writable vectorstore directory
RUN groupadd --system domainweave && \
    useradd --system --gid domainweave --create-home domainweave && \
    mkdir -p /app/data/vectorstore && \
    chown -R domainweave:domainweave /app

COPY --from=builder --chown=domainweave:domainweave /app/.venv /app/.venv
COPY --chown=domainweave:domainweave configs ./configs
COPY --chown=domainweave:domainweave alembic.ini ./alembic.ini
COPY --chown=domainweave:domainweave alembic ./alembic
COPY --chown=domainweave:domainweave scripts ./scripts
COPY --chown=domainweave:domainweave src ./src

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ENVIRONMENT=production \
    API_HOST=0.0.0.0 \
    API_PORT=8080

USER domainweave

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health/live', timeout=3).read()"]

# Production entrypoint: no --reload, respects proxy headers from reverse proxy
CMD ["uvicorn", "domainweave.main:app", "--host", "0.0.0.0", "--port", "8080", "--proxy-headers"]