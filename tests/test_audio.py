import struct

import numpy as np

from gapi_tts.audio import float32_to_pcm16


def test_pcm_is_clipped_signed_16_bit_little_endian():
    samples = np.array([-2, -1, -0.5, 0, 0.5, 1, 2], dtype=np.float32)
    expected = struct.pack("<7h", -32767, -32767, -16383, 0, 16383, 32767, 32767)
    assert float32_to_pcm16(samples) == expected
