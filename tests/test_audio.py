import io
import struct
import wave

import numpy as np
import pytest
from gapiring import SAMPLE_RATE

from gapi_tts.audio import float32_to_pcm16, make_wav, silence_pcm16


def test_pcm_is_clipped_signed_16_bit_little_endian():
    samples = np.array([-2, -1, -0.5, 0, 0.5, 1, 2], dtype=np.float32)
    expected = struct.pack("<7h", -32767, -32767, -16383, 0, 16383, 32767, 32767)
    assert float32_to_pcm16(samples) == expected


def test_rejects_non_finite_or_non_mono_samples():
    for samples in (np.array([np.nan], dtype=np.float32), np.zeros((2, 2), dtype=np.float32)):
        with pytest.raises(RuntimeError):
            float32_to_pcm16(samples)


@pytest.mark.parametrize("count", [0, 1, 6000, SAMPLE_RATE, 2 * SAMPLE_RATE + 123])
def test_pause_uses_exact_sample_count(count):
    blocks = list(silence_pcm16(count))
    assert all(len(block) <= SAMPLE_RATE * 2 for block in blocks)
    assert b"".join(blocks) == bytes(2 * count)


def test_wav_header_and_frames():
    pcm = struct.pack("<5h", 0, 1, -1, 32767, -32767)
    result = make_wav([pcm[:4], pcm[4:]])
    with wave.open(io.BytesIO(result), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 24_000)
        assert wav.getnframes() == 5
        assert wav.readframes(5) == pcm
