from __future__ import annotations

import logging
from collections.abc import Generator
from dataclasses import dataclass

import gapiring
from gapiring import SAMPLE_RATE
from gapiring._cuda import require_cuda
from gapiring.engine import PocketONNX, tags_for

from .audio import float32_to_pcm16, make_wav, silence_pcm16
from .config import (
    MODEL_PRECISION,
    MODEL_REPO,
    MODEL_REVISION,
    MODEL_VARIANT,
)
from .schemas import SpeechRequest
from .text import prepare_fragments

logger = logging.getLogger("uvicorn.error").getChild(__name__)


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
        self.default_temperature = float(engine.meta["temperature"])

    @classmethod
    def load(cls) -> Synthesizer:
        # fetch() otherwise accepts an upstream GAPIRING_REPO environment override.
        if gapiring.REPO != MODEL_REPO:
            raise RuntimeError(f"Only the original model repository {MODEL_REPO} is supported")
        require_cuda()
        logger.info("Loading %s (%s, FP32)", MODEL_REPO, MODEL_REVISION)
        root = gapiring.fetch(MODEL_VARIANT, precision=MODEL_PRECISION, revision=MODEL_REVISION)
        bundle = root / MODEL_VARIANT

        required = [f"voices/{voice}.npy" for voice in gapiring.VOICES]
        missing = [name for name in required if not (bundle / name).is_file()]
        if missing:
            raise RuntimeError(f"Incomplete Gapiring FP32 bundle: {', '.join(missing)}")

        synthesizer = cls(PocketONNX(bundle))
        logger.info("Gapiring Large v2 FP32 is ready")
        return synthesizer

    def prepare(self, request: SpeechRequest, max_input_chars: int) -> SynthesisPlan:
        tags = tags_for(
            request.role,
            request.manner,
            serious=request.serious,
            hesitant=request.hesitant,
        )
        fragments = prepare_fragments(request.input, request.normalize, max_input_chars)
        return SynthesisPlan(
            fragments=fragments,
            tags=tags,
            voice=request.voice,
            pause_samples=int(request.pause * SAMPLE_RATE),
            seed=request.seed,
            # None delegates the default to the model's own bundle.json.
            temperature=request.temperature,
        )

    def stream_pcm(self, plan: SynthesisPlan) -> Generator[bytes, None, None]:
        pause = None
        for index, fragment in enumerate(plan.fragments):
            if index and plan.pause_samples:
                if pause is None:
                    pause = silence_pcm16(plan.pause_samples)
                yield pause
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

