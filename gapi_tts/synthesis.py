from __future__ import annotations

import logging
from collections.abc import Generator
from dataclasses import dataclass

import gapiring
from gapiring import SAMPLE_RATE
from gapiring.engine import tags_for

from ._cuda import require_cuda
from .audio import float32_to_pcm16, make_wav, silence_pcm16
from .config import (
    MODEL_PRECISION,
    MODEL_REPO,
    MODEL_REVISION,
    MODEL_VARIANT,
)
from .cuda_runtime import CudaGraphPocketONNX, ValidatedContext
from .schemas import SpeechRequest
from .text import prepare_fragments

logger = logging.getLogger("uvicorn.error").getChild(__name__)


@dataclass(frozen=True)
class SynthesisPlan:
    fragments: tuple[str, ...]
    contexts: tuple[ValidatedContext, ...]
    tags: str
    voice: str
    pause_samples: int
    seed: int
    temperature: float | None


class Synthesizer:
    """HTTP-layer orchestration over the FP32 CUDA Graph engine."""

    def __init__(self, engine: CudaGraphPocketONNX) -> None:
        self._engine = engine
        self.default_temperature = float(engine.meta["temperature"])

    @classmethod
    def load(cls) -> Synthesizer:
        # fetch() otherwise accepts an upstream GAPIRING_REPO environment override.
        if gapiring.REPO != MODEL_REPO:
            raise RuntimeError(f"Only the original model repository {MODEL_REPO} is supported")
        require_cuda()
        logger.info("Loading %s (%s, FP32, CUDA Graphs)", MODEL_REPO, MODEL_REVISION)
        root = gapiring.fetch(MODEL_VARIANT, precision=MODEL_PRECISION, revision=MODEL_REVISION)
        bundle = root / MODEL_VARIANT

        required = [f"voices/{voice}.npy" for voice in gapiring.VOICES]
        missing = [name for name in required if not (bundle / name).is_file()]
        if missing:
            raise RuntimeError(f"Incomplete Gapiring FP32 bundle: {', '.join(missing)}")

        engine = CudaGraphPocketONNX(bundle)
        synthesizer = cls(engine)
        try:
            synthesizer.warmup()
        except BaseException:
            synthesizer.close()
            raise
        logger.info("Gapiring Large v2 FP32 is ready")
        return synthesizer

    def warmup(self) -> None:
        """Warm both voice prefixes and all graphs, on the GPU's owner thread."""
        tags = tags_for("assistant", "warm")
        for voice in gapiring.VOICES:
            chunks = self._engine.stream(
                "Assalomu alaykum, bu ovoz sinovi.", tags=tags,
                voice=voice, seed=42, temperature=0.3,
            )
            try:
                for _ in chunks:
                    pass
            finally:
                chunks.close()

    def close(self) -> None:
        # Drop model/session references on the same thread that owns CUDA Graphs.
        engine, self._engine = self._engine, None
        if engine is not None:
            engine.close()

    def prepare(self, request: SpeechRequest, max_input_chars: int) -> SynthesisPlan:
        tags = tags_for(
            request.role,
            request.manner,
            serious=request.serious,
            hesitant=request.hesitant,
        )
        fragments = prepare_fragments(request.input, request.normalize, max_input_chars)
        # Validate every fragment eagerly, before the HTTP response starts.
        return SynthesisPlan(
            fragments=fragments,
            contexts=tuple(self._engine.validate_context(fragment, tags, request.voice)
                           for fragment in fragments),
            tags=tags,
            voice=request.voice,
            pause_samples=int(request.pause * SAMPLE_RATE),
            seed=request.seed,
            # None delegates the default to the model's own bundle.json.
            temperature=request.temperature,
        )

    def stream_pcm(self, plan: SynthesisPlan) -> Generator[bytes, None, None]:
        pause = None
        for index, (fragment, context) in enumerate(zip(plan.fragments, plan.contexts, strict=True)):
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
                context=context,
            )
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

