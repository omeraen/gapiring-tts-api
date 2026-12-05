from __future__ import annotations

import io
import wave
from collections.abc import Iterable, Iterator

import numpy as np
from gapiring import SAMPLE_RATE
from numpy.typing import NDArray

from .config import SAMPLE_WIDTH

def float32_to_pcm16(samples: NDArray[np.float32]) -> bytes:
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise RuntimeError("Gapiring returned invalid mono audio samples")
    # Match the conversion used by the original Gapiring.save().
    return (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def silence_pcm16(samples: int) -> Iterator[bytes]:
    """Yield silence without allocating an entire potentially long pause."""
    block_samples = min(samples, SAMPLE_RATE)
    block = bytes(block_samples * SAMPLE_WIDTH)
    while samples >= block_samples > 0:
        yield block
        samples -= block_samples
    if samples:
        yield block[: samples * SAMPLE_WIDTH]


def make_wav(chunks: Iterable[bytes]) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(SAMPLE_WIDTH)
        output.setframerate(SAMPLE_RATE)
        for chunk in chunks:
            output.writeframesraw(chunk)
    return buffer.getvalue()

