"""Check Gapiring CUDA libraries, GPU access, and synthesis."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from contextlib import closing


def smoke(text: str) -> None:
    from gapiring import SAMPLE_RATE

    from gapi_tts.schemas import SpeechRequest
    from gapi_tts.synthesis import Synthesizer

    request = SpeechRequest(
        input=text, voice="f1", role="assistant", manner="warm",
        pause=0.25, normalize="literary", response_format="pcm",
    )
    synth = Synthesizer.load()
    try:
        plan = synth.prepare(request, max_input_chars=len(text))
        started = time.monotonic()
        with closing(synth.stream_pcm(plan)) as chunks:
            pcm = b"".join(chunks)
    finally:
        synth.close()
    if not any(pcm):
        raise RuntimeError("Synthesis produced empty or silent PCM16 audio")
    samples = len(pcm) // 2
    print(f"OK: {samples} PCM16 samples, {SAMPLE_RATE} Hz mono, "
          f"{samples / SAMPLE_RATE:.2f}s audio in {time.monotonic() - started:.2f}s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--libraries-only", action="store_true", help="verify distributions and library loading without a GPU")
    mode.add_argument("--smoke", action="store_true", help="load the pinned FP32 model and synthesize once (SERVICE MUST BE STOPPED)")
    parser.add_argument("--text", default="Assalomu alaykum, bu ovoz sinovi.", help="text to synthesize with --smoke")
    args = parser.parse_args()

    try:
        if args.libraries_only:
            from gapi_tts._cuda import check_libraries

            check_libraries(allow_missing_driver=True)
            print("OK: CUDA/cuDNN and ONNX Runtime GPU dependencies checked; driver/device and model must be tested at runtime")
        elif args.smoke:
            logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
            smoke(args.text)
        else:
            from gapi_tts._cuda import require_cuda

            require_cuda()
            print("OK: CUDA device is available; model inference not tested")
    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
