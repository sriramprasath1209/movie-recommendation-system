# Stage 1: Build dependencies into a reusable wheelhouse
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

COPY requirements.txt .
RUN pip wheel --no-cache-dir --wheel-dir /wheels -r requirements.txt

# Stage 2: Minimal non-root runtime image
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    DEBUG=False \
    MODEL_DIR=demo_model

WORKDIR /app

COPY --from=builder /wheels /wheels
COPY requirements.txt .
RUN pip install --no-cache-dir /wheels/* && rm -rf /wheels

# Create a non-root user for container security
RUN groupadd --system appuser && useradd --system --gid appuser --home /app appuser

COPY --chown=appuser:appuser . .

# Build static assets with WhiteNoise manifest storage
RUN SECRET_KEY=build-time-placeholder-only ALLOWED_HOSTS=localhost python manage.py collectstatic --noinput

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health/')" || exit 1

CMD ["gunicorn", "config.wsgi", "--workers", "1", "--threads", "4", "--bind", "0.0.0.0:8000"]
