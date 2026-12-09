"""Record and compare deterministic PCM16 checksums on the pinned FP32 model.

Run on a free CUDA device, with the service stopped. Use --output before a
runtime change and --compare afterwards in the same hardware/software
environment. Native tracing is separate from the timed PCM requests.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
import wave
from contextlib import closing
from pathlib import Path

import numpy as np
import onnxruntime as ort

from gapi_tts.config import MODEL_REVISION
from gapi_tts.schemas import SpeechRequest
from gapi_tts.synthesis import Synthesizer
from scripts.benchmark_cuda import TEXT, gpu_info, process_vram_mib


LONG_TEXT = (
    "Bugun shahrimizda yangi kutubxona ochildi. Endi yoshlar zamonaviy kitoblar va "
    "elektron manbalardan foydalanish imkoniga ega bo'ladilar. Bu maskan barcha uchun ochiq."
)


def requests() -> dict[str, SpeechRequest]:
    default = {
        "input": TEXT, "voice": "f1", "role": "assistant", "manner": "warm",
        "seed": 42, "temperature": 0.3, "normalize": None, "pause": 0.25,
        "response_format": "pcm",
    }

    def make(**kwargs):
        return SpeechRequest(**(default | kwargs))

    return {
        "f1": make(),
        "m1_eos": make(voice="m1"),
        "f1_seed_change": make(seed=123),
        "f1_long": make(input=LONG_TEXT, role="narrator", manner="article", serious=True, seed=7),
        "m1_long": make(input=LONG_TEXT, voice="m1", role="narrator", manner="article", serious=True, seed=7),
        "f1_zero": make(input="Salom! Bugun kayfiyatingiz qanday?", manner="calm",
                        seed=0, temperature=0.0, hesitant=True),
        "f1_zero_seed_change": make(input="Salom! Bugun kayfiyatingiz qanday?", manner="calm",
                                    seed=123, temperature=0.0, hesitant=True),
        "m1_emotional": make(input="Qanday yaxshi yangilik! Men bundan juda xursandman.",
                             voice="m1", role="emotional", manner="grateful", seed=33, temperature=0.6),
        "m1_multifragment": make(
            input=LONG_TEXT + " Kutubxona 2026-yilning 7-dekabrida ochildi. "
                              "Unda 1250 ta kitob va 50 ta elektron manba mavjud.",
            voice="m1", role="narrator", manner="news", normalize="literary",
            seed=12, temperature=0.3,
        ),
    }


def measure(synth: Synthesizer, plan) -> tuple[bytes, dict]:
    chunks = []
    start = time.perf_counter()
    with closing(synth.stream_pcm(plan)) as stream:
        for chunk in stream:
            if not chunks:
                ttfa_ms = 1000 * (time.perf_counter() - start)
            chunks.append(chunk)
    elapsed = time.perf_counter() - start
    pcm = b"".join(chunks)
    samples = np.frombuffer(pcm, dtype="<i2")
    assert samples.size and np.any(samples), "Empty or silent PCM"
    rate = synth._engine.meta["sample_rate"]
    duration = len(samples) / rate
    return pcm, {
        "sha256": hashlib.sha256(pcm).hexdigest(), "samples": len(samples),
        "audio_seconds": duration, "chunk_bytes": [len(chunk) for chunk in chunks],
        "ttfa_ms": ttfa_ms, "total_ms": elapsed * 1000, "speed": duration / elapsed,
    }


def record() -> dict:
    synth = Synthesizer.load()
    try:
        engine = synth._engine
        cases = requests()
        plans = {name: synth.prepare(request, 4096) for name, request in cases.items()}
        results = {}
        warmed_vram = process_vram_mib()
        for name, plan in plans.items():
            pcm, stats = measure(synth, plan)
            # Trace EOS separately so diagnostic device copies do not enter
            # the performance measurement. Check that tracing changes no audio.
            eoses, sampled = [], []

            def on_step(_conditioning, eos, latent):
                eoses.append(eos)
                sampled.append(latent is not None)

            engine.trace_hook = on_step
            try:
                traced, _ = measure(synth, plan)
            finally:
                engine.trace_hook = None
            assert traced == pcm, f"{name}: tracing changed the PCM"
            results[name] = {
                "request": cases[name].model_dump(), "fragments": plan.fragments, **stats,
                "frames": sum(sampled), "main_steps": len(eoses),
                "eos_stops": len(sampled) - sum(sampled),
                "eos_sha256": hashlib.sha256(np.asarray(eoses, dtype="<f4").tobytes()).hexdigest(),
                "process_vram_mib": process_vram_mib(),
            }

        for name, plan in plans.items():
            cancelled = plans["m1_long"] if plan.voice == "f1" else plans["f1_long"]
            with closing(synth.stream_pcm(cancelled)) as stream:
                assert next(stream)
            with wave.open(io.BytesIO(synth.wav(plan))) as wav:
                assert wav.getnchannels() == 1 and wav.getsampwidth() == 2
                assert wav.getframerate() == engine.meta["sample_rate"]
                checksum = hashlib.sha256(wav.readframes(wav.getnframes())).hexdigest()
                assert checksum == results[name]["sha256"], f"{name}: WAV PCM changed after cancellation"
        assert results["f1_zero"]["sha256"] == results["f1_zero_seed_change"]["sha256"]
        assert results["f1"]["sha256"] != results["f1_seed_change"]["sha256"]
        return {
            "environment": {
                "model_revision": MODEL_REVISION, "ort": ort.__version__,
                "cuda_version": getattr(ort, "cuda_version", None),
                "numpy": np.__version__, "gpu": gpu_info(),
            },
            "cases": results, "repeat_after_cancel": True, "wav_matches_pcm": True,
            "warmed_vram_mib": warmed_vram, "final_vram_mib": process_vram_mib(),
        }
    finally:
        synth.close()


def compare(before: dict, after: dict) -> None:
    assert before["cases"].keys() == after["cases"].keys(), "Different case sets"
    assert all(before["environment"][key] == after["environment"][key]
               for key in ("model_revision", "ort", "cuda_version", "numpy")), "Different software environment"
    for name, actual in after["cases"].items():
        previous = before["cases"][name]
        for key in ("request", "fragments", "sha256", "samples", "chunk_bytes",
                    "frames", "main_steps", "eos_stops", "eos_sha256"):
            assert previous[key] == actual[key], f"{name}: changed {key}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", type=Path, help="verify bitwise identity with a previous JSON report")
    args = parser.parse_args()
    # Use the canonical JSON forms for both freshly recorded and saved data.
    report = json.loads(json.dumps(record()))
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    if args.compare:
        compare(json.loads(args.compare.read_text()), report)
        print(f"OK: {len(report['cases'])} PCM16 and EOS checksums match")
    else:
        print(f"Recorded {len(report['cases'])} PCM16 and EOS checksums")


if __name__ == "__main__":
    main()
