FROM python:3.11.16-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/model-cache \
    ORT_DISABLE_TELEMETRY=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && useradd --create-home --uid 10001 tts \
    && mkdir -p /model-cache \
    && chown tts:tts /model-cache

COPY gapi_tts/ ./gapi_tts/
USER tts
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "gapi_tts.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
