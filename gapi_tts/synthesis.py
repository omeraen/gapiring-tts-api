from __future__ import annotations

import logging
import math
from collections.abc import Generator
from dataclasses import dataclass

import gapiring
from gapiring import SAMPLE_RATE
from gapiring.engine import PocketONNX, tags_for

from .audio import MAX_WAV_DATA_BYTES, float32_to_pcm16, make_wav, silence_pcm16
from .config import (
    DEFAULT_TEMPERATURE,
    MODEL_PRECISION,
    MODEL_REPO,
    MODEL_REVISION,
    MODEL_VARIANT,
    SAMPLE_WIDTH,
)
from .schemas import SpeechRequest
from .text import prepare_fragments

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SynthesisPlan:
    fragments: tuple[str, ...]
    tags: str
    voice: str
    pause_samples: int
    seed: int
    temperature: float | None


class Synthesizer:
    """HTTP-layer orchestration; all model inference stays in Gapiring."""

    def __init__(self, engine: PocketONNX) -> None:
        self._engine = engine
        if engine.meta["sample_rate"] != SAMPLE_RATE:
            raise RuntimeError("Unexpected Gapiring sample rate")
        self.default_temperature = float(engine.meta["temperature"])

    @classmethod
    def load(cls) -> Synthesizer:
        # fetch() otherwise accepts an upstream GAPIRING_REPO environment override.
        if gapiring.REPO != MODEL_REPO:
            raise RuntimeError(f"Only the original model repository {MODEL_REPO} is supported")
        logger.info("Loading %s (%s, FP32)", MODEL_REPO, MODEL_REVISION)
        root = gapiring.fetch(MODEL_VARIANT, precision=MODEL_PRECISION, revision=MODEL_REVISION)
        bundle = root / MODEL_VARIANT

        # The native loader can fall back to INT8 if the requested graph
        # doesn't exist. Refuse to start rather than silently change precision.
        required = (
            "text_conditioner.onnx",
            "flow_lm_main.onnx",
            "flow_lm_flow.onnx",
            "mimi_decoder.onnx",
            "bundle.json",
            "tokenizer.json",
            "voices/f1.npy",
            "voices/m1.npy",
        )
        missing = [name for name in required if not (bundle / name).is_file()]
        if missing:
            raise RuntimeError(f"Incomplete Gapiring FP32 bundle: {', '.join(missing)}")

        # The unmodified engine handles all ONNX sessions, states and cached
        # voice conditioning. Normalize once per API request, outside it.
        synthesizer = cls(PocketONNX(bundle, suffix="", normalize=None))
        if synthesizer.default_temperature != DEFAULT_TEMPERATURE:
            raise RuntimeError("Unexpected default temperature in the pinned model")
        logger.info("Gapiring Large v2 FP32 is ready")
        return synthesizer

    def prepare(self, request: SpeechRequest, max_input_chars: int) -> SynthesisPlan:
        fragments = prepare_fragments(request.input, request.normalize, max_input_chars)
        tags = tags_for(
            request.role,
            request.manner,
            serious=request.serious,
            hesitant=request.hesitant,
        )
        pause = request.pause * SAMPLE_RATE
        if not math.isfinite(pause):
            raise ValueError("pause is too large to represent in audio samples")
        pause_samples = int(pause)
        if (
            request.response_format == "wav"
            and pause_samples * SAMPLE_WIDTH * (len(fragments) - 1) > MAX_WAV_DATA_BYTES
        ):
            raise ValueError("Requested pauses exceed the RIFF/WAV size limit")
        return SynthesisPlan(
            fragments=fragments,
            tags=tags,
            voice=request.voice,
            pause_samples=pause_samples,
            seed=request.seed,
            # None delegates the default to the model's own bundle.json.
            temperature=request.temperature if "temperature" in request.model_fields_set else None,
        )

    def stream_pcm(self, plan: SynthesisPlan) -> Generator[bytes, None, None]:
        for index, fragment in enumerate(plan.fragments):
            if index:
                yield from silence_pcm16(plan.pause_samples)
            chunks = self._engine.stream(
                fragment,
                tags=plan.tags,
                voice=plan.voice,
                seed=plan.seed,
                temperature=plan.temperature,
                prepared=True,
            )
            # Closing the HTTP stream also closes the native generator.
            try:
                for samples in chunks:
                    if samples.size:
                        yield float32_to_pcm16(samples)
            finally:
                chunks.close()

    def wav(self, plan: SynthesisPlan) -> bytes:
        chunks = self.stream_pcm(plan)
        try:
            return make_wav(chunks)
        finally:
            chunks.close()

