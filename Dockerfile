# syntax=docker/dockerfile:1
# Multi-stage build: stage 1 builds wheels, stage 2 runs lean
FROM python:3.11-slim AS builder

WORKDIR /build
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
RUN pip install --upgrade pip && pip install -e ".[prod,auth]"

# Copy source for editable install to pick up local changes
COPY superbrain/ ./superbrain/
COPY gateway/ ./gateway/
COPY plugin/ ./plugin/
COPY tool/ ./tool/
COPY tests/ ./tests/

FROM python:3.11-slim AS runner

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SUPERBRAIN_JWT_SECRET=change-me-in-production \
    PORT=8000

# Create non-root user
RUN groupadd -g 999 appuser && \
    useradd -r -u 999 -g appuser -s /sbin/nologin appuser

# Install runtime deps only
RUN pip install --upgrade pip && pip install gunicorn "pyjwt>=2.8" "cryptography>=42.0"

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application source
COPY --chown=appuser:appuser superbrain/ ./superbrain/
COPY --chown=appuser:appuser gateway/ ./gateway/
COPY --chown=appuser:appuser plugin/ ./plugin/
COPY --chown=appuser:appuser tool/ ./tool/

USER appuser

EXPOSE 8000

# Run under Gunicorn with sync workers (simple, stable) or gevent for async
CMD ["gunicorn", "-w", "4", "-k", "sync", "-b", "0.0.0.0:8000", "--access-logfile", "-", "--error-logfile", "-", "superbrain.wsgi:app"]
