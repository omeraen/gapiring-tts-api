FROM python:3.11.16-slim-bookworm AS gapiring-builder

RUN apt-get update \
    && apt-get install -y --no-install-recommends patch \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir setuptools==80.9.0 wheel==0.45.1

WORKDIR /build
RUN pip download --no-deps --no-binary=:all: --no-build-isolation gapiring==0.2.0 \
    && tar -xzf gapiring-0.2.0.tar.gz
COPY patches/gapiring-cuda-provider.patch patches/gapiring-cuda-io-binding.patch ./
WORKDIR /build/gapiring-0.2.0
RUN patch --batch --forward --fuzz=0 -p1 < ../gapiring-cuda-provider.patch \
    && patch --batch --forward --fuzz=0 -p1 < ../gapiring-cuda-io-binding.patch \
    && pip wheel --no-deps --no-build-isolation --wheel-dir /wheels .

FROM scratch AS gapiring-wheel
COPY --from=gapiring-builder /wheels/ /

FROM python:3.11.16-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/model-cache \
    NVIDIA_TF32_OVERRIDE=0

WORKDIR /app
COPY requirements.txt ./
COPY --from=gapiring-builder /wheels/ ./.wheels/
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt \
    && pip check \
    && useradd --create-home --uid 10001 tts \
    && mkdir -p /model-cache \
    && chown tts:tts /model-cache

COPY gapi_tts/ ./gapi_tts/
COPY scripts/check_gapiring_cuda.py ./scripts/check_gapiring_cuda.py
RUN python -m scripts.check_gapiring_cuda --libraries-only
USER tts
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "gapi_tts.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
