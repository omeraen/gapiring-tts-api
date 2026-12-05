"""Run the official high-level FP32 model without the HTTP service."""

import argparse
import time

from gapiring import Gapiring, SAMPLE_RATE
import numpy as np

from gapi_tts.config import MODEL_REVISION


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default="Assalomu alaykum!")
    args = parser.parse_args()

    start = time.monotonic()
    tts = Gapiring("large", precision="full", revision=MODEL_REVISION)
    print(f"Model loaded in {time.monotonic() - start:.2f}s")
    audio = tts.speak(args.text, voice="f1", role="assistant", manner="warm")
    assert tts.sample_rate == SAMPLE_RATE
    assert audio.ndim == 1 and audio.dtype == np.float32
    assert audio.size and np.isfinite(audio).all() and np.any(audio)
    print(f"OK: {audio.size} Float32 samples, {SAMPLE_RATE} Hz, {audio.size / SAMPLE_RATE:.2f}s")


if __name__ == "__main__":
    main()
