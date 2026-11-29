# AIML-35 image: FastAPI + OCR (Tesseract) + speech (faster-whisper) + video (FFmpeg/OpenCV), CPU only.
# Builds for x86-64 and ARM64 (e.g. Oracle Cloud Always Free Ampere A1).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MMQA_ENV=production \
    MMQA_DATA_DIR=/data \
    MMQA_MODEL_DIR=/opt/models \
    HF_HOME=/opt/hf \
    PORT=8000

RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng ffmpeg curl sqlite3 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
RUN pip install -r backend/requirements.txt

# Bake the models into the image so the first upload does not wait for a download. Both steps are optional:
# without the files the app still runs (speech model fetched on first audio upload; semantic layer off).
ARG WHISPER_MODEL=base
ARG SEMANTIC_MODELS=true
ENV WHISPER_MODEL=${WHISPER_MODEL}
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('${WHISPER_MODEL}', device='cpu', compute_type='int8')" \
 || echo "Whisper model not pre-downloaded; it will be fetched on first audio upload."
COPY backend/scripts/fetch_models.py backend/scripts/fetch_models.py
RUN if [ "$SEMANTIC_MODELS" = "true" ]; then python backend/scripts/fetch_models.py || echo "Semantic models not fetched; lexical engine only."; fi

COPY backend backend
COPY frontend frontend

# Run as an unprivileged user; /data is the only writable path (mount a volume there).
RUN useradd --create-home --uid 10001 app && mkdir -p /data && chown -R app:app /data /opt/hf
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD curl -fs http://localhost:${PORT}/api/health || exit 1

# One worker process: SQLite and the in-memory rate limiter assume it. Ingestion runs in a background thread pool.
CMD ["sh", "-c", "uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
