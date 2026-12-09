"""Check the FP32 CUDA engine on a real GPU (stop the service first).

Compare bounded teacher-forced tensor traces with the unmodified CPU ONNX
graphs in a separate process, then exercise EOS, cache limits, cancellation,
reproducibility and memory on the production CUDA Graph implementation.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from gapiring.engine import tags_for

from gapi_tts.cuda_runtime import CudaGraphPocketONNX
from scripts.benchmark_cuda import TEXT, assignments, pinned_bundle, process_vram_mib, sessions


@dataclass(frozen=True)
class Case:
    name: str
    text: str
    voice: str
    role: str = "assistant"
    manner: str = "warm"
    seed: int = 42
    temperature: float = 0.3
    serious: bool = False
    hesitant: bool = False

    @property
    def tags(self) -> str:
        return tags_for(self.role, self.manner, serious=self.serious, hesitant=self.hesitant)


CASES = (
    Case("f1", TEXT, "f1"),
    Case("m1", TEXT, "m1"),
    Case("f1_seed_change", TEXT, "f1", seed=123),
    Case("f1_zero", "Salom! Bugun kayfiyatingiz qanday?", "f1", manner="calm", seed=0,
         temperature=0.0, hesitant=True),
    Case("f1_zero_seed_change", "Salom! Bugun kayfiyatingiz qanday?", "f1", manner="calm", seed=123,
         temperature=0.0, hesitant=True),
    Case("m1_long", "Bugun shahrimizda yangi kutubxona ochildi. Endi yoshlar zamonaviy kitoblar va "
         "elektron manbalardan foydalanish imkoniga ega bo'ladilar. Bu maskan barcha uchun ochiq.",
         "m1", role="narrator", manner="article", serious=True, seed=7),
    Case("m1_emotional", "Qanday yaxshi yangilik! Men bundan juda xursandman.", "m1",
         role="emotional", manner="grateful", seed=33, temperature=0.6),
)


@contextmanager
def traces(model):
    conditions, eoses, latents = [], [], []

    def append(conditioning, eos, latent):
        condition = np.asarray(conditioning)
        assert condition.dtype == np.float32
        conditions.append(condition.reshape(-1).copy())
        eoses.append(float(eos))
        if latent is None:
            latents.append(None)
        else:
            assert np.asarray(latent).dtype == np.float32
            latents.append(np.asarray(latent).reshape(-1).copy())

    model.trace_hook = append
    try:
        yield conditions, eoses, latents
    finally:
        model.trace_hook = None


def stream(model, case):
    return model.stream(case.text, case.tags, case.voice, seed=case.seed,
                        temperature=case.temperature)


def collect(model, case) -> tuple[dict, dict]:
    with traces(model) as (conditions, eoses, latents):
        with closing(stream(model, case)) as generator:
            chunks = [chunk.copy() for chunk in generator]
    frame = model.meta["samples_per_frame"]
    assert chunks and chunks[0].size == frame, f"{case.name}: TTFA chunk must contain one latent"
    assert all(chunk.dtype == np.float32 and chunk.ndim == 1 and
               0 < chunk.size <= 3 * frame and chunk.size % frame == 0 and
               np.isfinite(chunk).all() for chunk in chunks), f"{case.name}: damaged audio chunk"
    audio = np.concatenate(chunks)
    assert np.any(audio), f"{case.name}: silent audio"
    generated = [latent for latent in latents if latent is not None]
    tensors = {
        "conditioning": np.stack(conditions),
        "eos": np.asarray(eoses, dtype=np.float32),
        "latents": np.stack(generated),
        "audio": audio,
        "chunks": np.array([len(chunk) for chunk in chunks], dtype=np.int64),
    }
    assert all(np.isfinite(tensor).all() for tensor in tensors.values()), f"{case.name}: nonfinite model output"
    assert tensors["conditioning"].shape[1:] == (model.dim,)
    assert tensors["latents"].shape[1:] == (model.ldim,)
    assert len(audio) == frame * len(generated)
    assert len(eoses) == len(conditions) == len(latents)
    # Independently reproduce the documented stopping rule, not just duration.
    m = model.meta
    ids = model.tokens(case.text, case.tags)
    max_gen = int((len(ids) / m["tokens_per_second_estimate"] + m["gen_seconds_padding"]) * m["frame_rate"])
    after = (3 if len(case.text.split()) <= 4 else 1) + 2
    eos_step = next((step for step, eos in enumerate(eoses)
                     if step >= m["min_frames_before_eos"] and eos > m["eos_threshold"]), None)
    expected = max_gen if eos_step is None else min(max_gen, eos_step + after)
    stopped = expected < max_gen
    assert len(generated) == expected, f"{case.name}: incorrect EOS stopping frame"
    assert len(latents) == expected + int(stopped), f"{case.name}: incorrect Main evaluation count"
    assert all(latent is not None for latent in latents[:expected]), f"{case.name}: skipped samples"
    if stopped:
        assert latents[-1] is None, f"{case.name}: sampled noise after stopping"
    result = {
        "tokens": len(ids), "max_gen": max_gen, "eos_step": eos_step,
        "frames": len(generated), "stopped_by_eos": stopped,
        "audio_seconds": len(audio) / m["sample_rate"],
        "audio_rms": float(np.sqrt(np.mean(audio ** 2))),
        "peak_abs": float(np.max(np.abs(audio))),
    }
    return tensors, result


def equal_tensors(left, right, label):
    for key in left:
        assert np.array_equal(left[key], right[key]), f"Nonreproducible {key}: {label}"


def context_limit(model, case) -> dict:
    from gapi_tts.cuda_runtime import MAX_CACHE_CAPACITY

    m = model.meta
    # Check the nearest tokenizer-level boundary using the original maximum
    # generation formula (not an estimated number of characters).
    voice_length = np.load(model.dir / "voices" / f"{case.voice}.npy", mmap_mode="r").shape[1]

    def text(count):
        return "Salom! " * count

    def needed(count):
        tokens = len(model.tokens(text(count), case.tags))
        max_gen = int((tokens / m["tokens_per_second_estimate"] + m["gen_seconds_padding"]) * m["frame_rate"])
        return voice_length + tokens + max_gen

    low, high = 1, 1
    while needed(high) <= MAX_CACHE_CAPACITY:
        high *= 2
    while low + 1 < high:
        middle = (low + high) // 2
        if needed(middle) <= MAX_CACHE_CAPACITY:
            low = middle
        else:
            high = middle
    model.validate_context(text(low), case.tags, case.voice)
    try:
        model.validate_context(text(high), case.tags, case.voice)
    except ValueError:
        pass
    else:
        raise AssertionError("Over-capacity context was accepted")
    return {"capacity": MAX_CACHE_CAPACITY, "accepted_positions": needed(low), "rejected_positions": needed(high)}


def cache_last_slot(model, capacity: int) -> dict:
    """Exercise the exact last legal KV slot on GPU and guard the next one."""
    cache = model._cache_for(capacity)
    pointers = cache.pointers
    model._reset(cache)
    model._stream.synchronize()
    model._set_position(cache, cache.capacity - 1)
    model._stream.upload(model._sequence, model._bos_host)
    eos = model._decode_step(cache)
    assert np.isfinite(eos)
    assert cache.position == cache.capacity
    assert int(model._position.numpy().item()) == cache.capacity
    assert cache.pointers == pointers
    # Inspect K/V tensors individually: copying the entire 1536 MiB cache risks OOM.
    probe = ort.OrtValue.ortvalue_from_shape_and_type(cache.shape, np.float32, "cuda", 0)
    changed = 0
    for pointer in pointers:
        model._stream.copy(probe.data_ptr(), pointer, probe.tensor_size_in_bytes())
        model._stream.synchronize()
        contents = probe.numpy()
        assert np.isfinite(contents).all()
        assert not np.any(contents[..., :cache.capacity - 1, :]), "Decode wrote outside the requested K/V slot"
        changed += int(np.count_nonzero(contents[..., -1, :]))
    assert changed > 0, "KV last slot was not updated"
    try:
        model._decode_step(cache)
    except ValueError:
        pass
    else:
        raise AssertionError("Out-of-bounds decode was accepted")
    return {"capacity": cache.capacity, "position_after_decode": cache.position,
            "changed_values": changed, "addresses_unchanged": True, "overflow_rejected": True,
            "process_vram_mib": process_vram_mib()}


def near_limit_prefill(model, case) -> dict:
    """Exercise all capture buckets, maximum-fragment cancellation and EOS."""
    from gapi_tts.cuda_runtime import CACHE_CAPACITIES, MAX_CACHE_CAPACITY

    frame = model.meta["samples_per_frame"]
    # Retain all smaller captured graphs before exercising the largest one.
    # These prompts select the 1024 and 2048 buckets on the pinned tokenizer.
    for prompt in (" ".join(["Salom!"] * 25), "😀" * 40):
        with closing(model.stream(prompt, case.tags, case.voice, seed=case.seed,
                                  temperature=case.temperature)) as generator:
            first = next(generator)
            assert first.shape == (frame,) and np.isfinite(first).all()

    text = "😀" * 200
    ids = model.tokens(text, case.tags)
    max_gen, required = model._request_limits(ids, case.voice)
    assert required <= MAX_CACHE_CAPACITY
    with closing(model.stream(text, case.tags, case.voice, seed=case.seed,
                              temperature=case.temperature)) as generator:
        first = next(generator)
        assert first.shape == (frame,) and np.isfinite(first).all()
    peak_vram = process_vram_mib()
    frames, next_sample = 0, 96
    with closing(model.stream(text, case.tags, case.voice, seed=case.seed,
                              temperature=case.temperature)) as generator:
        for chunk in generator:
            assert chunk.size > 0 and chunk.size % frame == 0 and np.isfinite(chunk).all()
            frames += chunk.size // frame
            if frames >= next_sample:
                peak_vram = max(peak_vram, process_vram_mib())
                next_sample += 96
    peak_vram = max(peak_vram, process_vram_mib())
    assert 0 < frames <= max_gen
    assert model.cache_capacities == CACHE_CAPACITIES
    return {"tokens": len(ids), "required_positions": required, "allocated_capacities": model.cache_capacities,
            "process_vram_mib": process_vram_mib(), "peak_vram_mib": peak_vram, "first_frame_finite": True,
            "full_audio_frames": frames, "max_gen": max_gen, "full_request_finite": True}


# Thirteen frames include the BOS step and four subsequent 3-frame
# Mimi chunks. This is a tensor-consistency probe, not CPU synthesis: the
# full autoregressive EOS rule is checked independently on the CUDA engine.
PROBE_FRAMES = 13


def cpu_probe(output: Path) -> None:
    from scripts._cpu_probe import load_original

    original = load_original(pinned_bundle())
    s0, s1 = np.zeros((1, 1), np.float32), np.ones((1, 1), np.float32)
    empty_seq = np.zeros((1, 0, original.ldim), np.float32)
    empty_text = np.zeros((1, 0, original.dim), np.float32)
    frame = original.meta["samples_per_frame"]
    probe_chunks = [1, 3, 3, 3, 3]
    assert sum(probe_chunks) == PROBE_FRAMES
    all_tensors = {}

    for case in CASES:
        rng = np.random.default_rng(case.seed)
        std = float(np.sqrt(case.temperature))
        ids = original.tokens(case.text, case.tags, prepared=True)
        embeddings = original.text_cond.run(None, {"token_ids": np.array([ids], np.int64)})[0]
        _, _, state = original._main(empty_seq, embeddings, original.voice_state(case.voice))
        sequence = np.full((1, 1, original.ldim), np.nan, np.float32)
        conditions, eoses, latents = [], [], []
        for _ in range(PROBE_FRAMES):
            condition, eos, state = original._main(sequence, empty_text, state)
            noise = (rng.standard_normal((1, original.ldim)) * std).astype(np.float32)
            latent = noise + original.flow.run(None, {"c": condition, "s": s0, "t": s1, "x": noise})[0]
            conditions.append(condition.reshape(-1).copy())
            eoses.append(eos)
            latents.append(latent.reshape(-1).copy())
            sequence = latent[:, None, :]

        # Decode the exact same sampled CPU latents on both sides to measure
        # the unchanged Mimi graph independently of autoregressive drift.
        latents = np.stack(latents)
        states = original._init(original.meta["mimi_state_manifest"])
        chunks = []
        offset = 0
        for count in probe_chunks:
            feed = {"latent": latents[offset:offset + count].reshape(1, count, original.ldim)}
            feed.update({m["input_name"]: value
                         for m, value in zip(original.meta["mimi_state_manifest"], states, strict=True)})
            audio, *states = original.dec.run(None, feed)
            audio = audio.reshape(-1)
            if not chunks:
                fade = original.meta["fade_in_samples"]
                audio[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
            chunks.append(audio)
            offset += count
        tensors = {
            "conditioning": np.stack(conditions),
            "eos": np.asarray(eoses, dtype=np.float32),
            "latents": latents,
            "chunks": np.array(probe_chunks, dtype=np.int64) * frame,
            "audio": np.concatenate(chunks),
        }
        assert all(np.isfinite(value).all() for value in tensors.values())
        all_tensors.update({f"{case.name}/{key}": value for key, value in tensors.items()})
        print("CPU FP32 probe", case.name, PROBE_FRAMES, "frames", file=sys.stderr, flush=True)
    np.savez(output, **all_tensors)


def teacher_forced(model, case, reference) -> dict:
    """Use the original CPU latent history and NumPy noise at every step.

    Separate FP32 error in the transformed transformer/Flow kernels from
    autoregressive sensitivity. Also verify the untouched Mimi Decoder on
    identical latent inputs rather than on diverging generated histories.
    """
    ids = model.tokens(case.text, case.tags)
    _, required = model._request_limits(ids, case.voice)
    cache = model._prefill_request(ids, case.voice, required)
    ref_latents = reference[f"{case.name}/latents"]
    ref_eos = reference[f"{case.name}/eos"]
    ref_chunks = reference[f"{case.name}/chunks"]
    rng = np.random.default_rng(case.seed)
    std = float(np.sqrt(case.temperature))
    conditions, eoses, latents = [], [], []
    for step in range(len(ref_eos)):
        sequence = model._bos_host if step == 0 else ref_latents[step - 1].reshape(1, 1, model.ldim)
        model._stream.upload(model._sequence, sequence)
        eoses.append(model._decode_step(cache))
        conditions.append(model._conditioning.numpy().reshape(-1).copy())
        if step < len(ref_latents):
            model._sample((rng.standard_normal((1, model.ldim)) * std).astype(np.float32))
            model._stream.synchronize()
            latents.append(model._sequence.numpy().reshape(-1).copy())
    dstate = model._init(model.meta["mimi_state_manifest"])
    chunks = []
    offset = 0
    frame = model.meta["samples_per_frame"]
    for chunk_size in ref_chunks:
        count = int(chunk_size) // frame
        latent = ort.OrtValue.ortvalue_from_numpy(
            ref_latents[offset:offset + count].reshape(1, count, model.ldim), "cuda", 0
        )
        audio, *dstate = model._decoder.run(latent, dstate)
        audio = audio.numpy().reshape(-1)
        if not chunks:
            fade = model.meta["fade_in_samples"]
            n = min(fade, audio.size)
            audio[:n] *= np.linspace(0, 1, fade, dtype=np.float32)[:n]
        chunks.append(audio)
        offset += count
    assert offset == len(ref_latents)
    return {
        "conditioning": np.stack(conditions), "eos": np.array(eoses, dtype=np.float32),
        "latents": np.stack(latents), "audio": np.concatenate(chunks),
    }


def validate_gpu(cpu_path: Path) -> tuple[dict, dict]:
    from gapi_tts.cuda_runtime import CACHE_CAPACITIES, MAX_CACHE_CAPACITY

    model = CudaGraphPocketONNX(pinned_bundle())
    try:
        placement = assignments(model)
        for name, session in sessions(model).items():
            provider = session.get_provider_options()["CUDAExecutionProvider"]
            assert provider["use_tf32"] == "0", name
        for name in ("text_cond", "main", "flow"):
            assert placement[name].get("CPUExecutionProvider", 0) == 0, f"{name} falls back to CPU"
            assert placement[name].get("CUDAExecutionProvider", 0) > 0, f"{name} has no CUDA nodes"

        all_tensors, results = {}, {}
        for case in CASES:
            tensors, result = collect(model, case)
            all_tensors[case.name] = tensors
            results[case.name] = result
            print("CUDA Graph", case.name, result, file=sys.stderr, flush=True)

        # Identical seed, voice and tags must repeat even after another
        # request and a cancelled generator; temperature zero ignores seed.
        equal_tensors(all_tensors["f1_zero"], all_tensors["f1_zero_seed_change"], "temperature=0")
        assert not np.array_equal(all_tensors["f1"]["latents"], all_tensors["f1_seed_change"]["latents"])
        for cancelled in (CASES[0], CASES[1]):
            with closing(stream(model, cancelled)) as generator:
                assert next(generator).size
            repeated, _ = collect(model, cancelled)
            equal_tensors(all_tensors[cancelled.name], repeated, "cancel + reuse")

        # ORT arenas retain reservation; check settled high-water memory.
        memory = []
        for _ in range(6):
            for case in CASES[:2]:
                with closing(stream(model, case)) as generator:
                    sound = np.concatenate(list(generator))
                assert np.array_equal(sound, all_tensors[case.name]["audio"]), "Repeated request changed audio"
            memory.append(process_vram_mib())
        settled = memory[2:]
        assert max(settled) - min(settled) <= 64, f"Unexpected steady-state VRAM growth: {memory}"

        context = context_limit(model, CASES[0])
        boundary = cache_last_slot(model, CACHE_CAPACITIES[0])
        repeated, _ = collect(model, CASES[0])
        equal_tensors(all_tensors["f1"], repeated, "exact cache boundary + reuse")
        comparisons = {}
        with np.load(cpu_path) as reference:
            for case in CASES:
                actual = teacher_forced(model, case, reference)
                fixed = {key: errors(reference[f"{case.name}/{key}"], value)
                         for key, value in actual.items()}
                threshold = model.meta["eos_threshold"]
                expected_eos = reference[f"{case.name}/eos"]
                comparisons[case.name] = {
                    "probe_frames": PROBE_FRAMES,
                    "teacher_forced": fixed,
                    "teacher_forced_eos_decisions_changed": int(np.count_nonzero(
                        (expected_eos > threshold) != (actual["eos"] > threshold)
                    )),
                }
                print("CPU/GPU", case.name, json.dumps(comparisons[case.name]), file=sys.stderr, flush=True)
        assert_equivalent(comparisons)
        stress = near_limit_prefill(model, CASES[1])
        print("CUDA Graph near-limit stress", stress, file=sys.stderr, flush=True)
        largest_boundary = cache_last_slot(model, MAX_CACHE_CAPACITY)
        print("CUDA Graph largest cache last slot", largest_boundary, file=sys.stderr, flush=True)
        repeated, _ = collect(model, CASES[0])
        equal_tensors(all_tensors["f1"], repeated, "near-limit cancellation + reuse")
        return {
            "cases": results, "assignments": placement, "steady_state_vram_mib": memory,
            "context_limit": context, "last_cache_slot": boundary,
            "largest_cache_last_slot": largest_boundary,
            "near_limit_prefill": stress, "eos_threshold": model.meta["eos_threshold"],
            "cancel_and_repeat": True, "zero_temperature": True,
        }, comparisons
    finally:
        model.close()


def errors(reference, graph) -> dict:
    # Compute statistics in float64 to avoid masking tiny FP32 differences.
    reference = np.asarray(reference, dtype=np.float64)
    graph = np.asarray(graph, dtype=np.float64)
    assert reference.shape == graph.shape and reference.size
    assert np.isfinite(reference).all() and np.isfinite(graph).all()
    delta = graph - reference
    rms = float(np.sqrt(np.mean(delta ** 2)))
    relative = rms / max(float(np.sqrt(np.mean(reference ** 2))), 1e-12)
    return {"max_abs": float(np.max(np.abs(delta))), "rms": rms, "relative_rms": relative}


def assert_equivalent(comparisons: dict) -> None:
    # Strict per-step FP32 equivalence with identical inputs. Relative RMS
    # avoids unstable relative errors near zero. Absolute limits protect
    # individual features/logits; the full GPU EOS rule is independently
    # checked on the free-running CUDA streams.
    for name, metrics in comparisons.items():
        fixed = metrics["teacher_forced"]
        for key in ("conditioning", "latents"):
            assert fixed[key]["relative_rms"] <= 5e-6, (name, key, fixed[key])
            assert fixed[key]["max_abs"] <= 5e-5, (name, key, fixed[key])
        assert fixed["eos"]["max_abs"] <= 5e-5, (name, fixed["eos"])
        assert metrics["teacher_forced_eos_decisions_changed"] == 0, name
        assert fixed["audio"]["relative_rms"] <= 1e-5 and fixed["audio"]["max_abs"] <= 1e-5, name


def validate() -> dict:
    with tempfile.TemporaryDirectory(prefix="gapi-equivalence-") as tmp:
        cpu_path, report_path = Path(tmp) / "cpu.npz", Path(tmp) / "report.json"
        subprocess.run([sys.executable, "-m", "scripts.validate_cuda", "--_cpu-output", str(cpu_path)],
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, check=True, stdout=sys.stderr)
        # Exit the CUDA process before running subsequent GPU checks so
        # ORT's process-global CUDA allocator cannot keep VRAM reserved.
        subprocess.run([sys.executable, "-m", "scripts.validate_cuda", "--_gpu-input", str(cpu_path),
                        "--output", str(report_path)], check=True, stdout=sys.stderr)
        return json.loads(report_path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="save numerical comparison JSON outside the source tree")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--_cpu-output", type=Path, help=argparse.SUPPRESS)
    phase.add_argument("--_gpu-input", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args._cpu_output is not None:
        cpu_probe(args._cpu_output)
        return
    if args._gpu_input is not None:
        measurements, comparisons = validate_gpu(args._gpu_input)
        result = {"measurements": measurements, "comparison": comparisons}
    else:
        result = validate()
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
