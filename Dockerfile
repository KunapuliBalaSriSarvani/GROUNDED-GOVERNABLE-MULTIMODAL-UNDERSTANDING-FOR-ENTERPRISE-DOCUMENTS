# AIML-35 production image: FastAPI + OCR (Tesseract) + speech (faster-whisper) + video (FFmpeg/OpenCV), CPU only.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MMQA_ENV=production \
    MMQA_DATA_DIR=/data \
    HF_HOME=/opt/hf \
    PORT=8000

RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng ffmpeg curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
RUN pip install -r backend/requirements.txt

# Bake the speech model into the image so the first audio upload does not wait for a download.
ARG WHISPER_MODEL=base
ENV WHISPER_MODEL=${WHISPER_MODEL}
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('${WHISPER_MODEL}', device='cpu', compute_type='int8')" \
 || echo "Whisper model not pre-downloaded; it will be fetched on first audio upload."

COPY backend backend
COPY frontend frontend
RUN mkdir -p /data

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD curl -fs http://localhost:${PORT}/api/health || exit 1

# One worker: SQLite storage and the in-memory rate limiter assume a single process.
CMD ["sh", "-c", "uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
