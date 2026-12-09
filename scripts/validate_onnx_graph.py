"""Validate converted FP32 Main and TensorScatter aliasing on CUDA.

Stop the service before running. A separate CPU-only test process evaluates
the unmodified ONNX graphs to provide independent tensor expectations.
The converted Main must execute entirely on CUDA.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
from gapiring.engine import tags_for
from onnx import TensorProto, helper

from gapi_tts._cuda import require_cuda
from gapi_tts.onnx_graph import kv_names, prepare_optimized_models
from scripts.benchmark_cuda import TEXT, pinned_bundle


def _gpu(array):
    return ort.OrtValue.ortvalue_from_numpy(array, "cuda", 0)


def _session_options(profile_dir: Path | None = None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    if profile_dir is not None:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile_dir / "flow_lm_main_validation")
    return options


def _session(model, options):
    return ort.InferenceSession(model, options, providers=[("CUDAExecutionProvider", {
        "use_tf32": "0", "enable_cuda_graph": "1",
    })], enable_fallback=False)


def _run_id(graph_id):
    options = ort.RunOptions()
    options.add_run_config_entry("gpu_graph_id", str(graph_id))
    return options


def cpu_main_probe(bundle: Path, output: Path) -> None:
    from scripts._cpu_probe import load_original

    empty_sequence = np.empty((1, 0, 32), np.float32)
    empty_text = np.empty((1, 0, 1024), np.float32)
    rng = np.random.default_rng(42)
    sequences = [np.full((1, 1, 32), np.nan, np.float32)] + [
        (rng.standard_normal((1, 1, 32)) * 0.3).astype(np.float32) for _ in range(3)
    ]
    original = load_original(bundle)
    ids = original.tokens(TEXT, tags_for("assistant", "warm"), prepared=True)
    text = original.text_cond.run(None, {"token_ids": np.array([ids], np.int64)})[0]
    manifest = original.meta["flow_lm_state_manifest"]
    tensors = {}
    for voice in ("m1", "f1"):
        prefix = np.load(bundle / "voices" / f"{voice}.npy")
        state = original._init(manifest)
        inputs = [(empty_sequence, prefix), (empty_sequence, text)]
        inputs.extend((sequence, empty_text) for sequence in sequences)
        for step, (sequence, embeddings) in enumerate(inputs):
            feed = {"sequence": sequence, "text_embeddings": embeddings}
            feed.update({m["input_name"]: value for m, value in zip(manifest, state, strict=True)})
            condition, eos, *state = original.main.run(None, feed)
            key = f"{voice}/{step}"
            tensors[key + "/sequence"] = sequence
            tensors[key + "/embeddings"] = embeddings
            tensors[key + "/condition"] = condition
            tensors[key + "/eos"] = eos
            tensors.update({f"{key}/{m['input_name']}": value
                            for m, value in zip(manifest, state, strict=True) if m["key"] in ("k", "v")})
    np.savez(output, **tensors)


def validate_main(bundle: Path, profile_dir: Path):
    # The CPU probe must exit before the CUDA session allocates model weights.
    with tempfile.TemporaryDirectory(prefix="gapi-main-probe-") as temporary:
        reference_path = Path(temporary) / "main.npz"
        subprocess.run([sys.executable, "-m", "scripts.validate_onnx_graph",
                        "--_cpu-output", str(reference_path)],
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, check=True)
        with np.load(reference_path) as reference:
            return compare_main(bundle, profile_dir, reference)


def compare_main(bundle: Path, profile_dir: Path, reference):
    require_cuda()
    empty_text = np.empty((1, 0, 1024), np.float32)
    model = prepare_optimized_models(bundle)
    session = _session(str(model / "flow_lm_main.onnx"), _session_options(profile_dir))
    placement = Counter(subgraph.ep_name for subgraph in session.get_provider_graph_assignment_info()
                        for _ in subgraph.get_nodes())
    assert set(placement) == {"CUDAExecutionProvider"}, placement
    # A nonzero padding canary catches attention that incorrectly reads
    # padded tokens. Reuse the same buffers across different voice prefixes.
    capacity = 256
    caches = {k: _gpu(np.full((1, 16, capacity, 64), 0.75, np.float32)) for k in kv_names()}
    position = _gpu(np.zeros(1, np.int64))
    updated = _gpu(np.zeros(1, np.int64))
    condition = _gpu(np.zeros((1, 1024), np.float32))
    eos = _gpu(np.zeros((1, 1), np.float32))
    sequence_buffer = _gpu(np.empty((1, 1, 32), np.float32))

    def bind(sequence, embeddings, offsets):
        binding = session.io_binding()
        for name, value in {
            "sequence": sequence, "text_embeddings": embeddings, "position": position,
            "query_offsets": offsets, **caches,
        }.items():
            binding.bind_ortvalue_input(name, value)
        for name, value in {"conditioning": condition, "eos_logit": eos,
                            "out_position": updated}.items():
            binding.bind_ortvalue_output(name, value)
        for name, cache in caches.items():
            binding.bind_ortvalue_output("out_" + name, cache)
        return binding

    decode = bind(sequence_buffer, _gpu(empty_text), _gpu(np.zeros((1, 1), np.int64)))
    results = {}
    for voice in ("m1", "f1"):
        pos = 0
        maxima = {"conditioning": 0.0, "eos": 0.0, "kv": 0.0}
        for step in range(6):
            key = f"{voice}/{step}"
            sequence, embeddings = reference[key + "/sequence"], reference[key + "/embeddings"]
            count = sequence.shape[1] + embeddings.shape[1]
            position.update_inplace(np.array([pos], np.int64))
            if sequence.shape[1]:
                sequence_buffer.update_inplace(sequence)
                binding = decode
                options = _run_id(0)
            else:
                binding = bind(_gpu(sequence), _gpu(embeddings),
                               _gpu(np.arange(count, dtype=np.int64)[None, :]))
                options = _run_id(-1)
            session.run_with_iobinding(binding, options)
            pos += count
            assert updated.numpy().item() == pos

            def check(label, actual, expected):
                np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=5e-5)
                maxima[label] = max(maxima[label], float(np.max(abs(actual - expected))))

            check("conditioning", condition.numpy(), reference[key + "/condition"])
            check("eos", eos.numpy(), reference[key + "/eos"])
            for name, value in caches.items():
                check("kv", value.numpy()[:, :, :pos, :], reference[key + "/" + name])
            bound = binding.get_outputs()[3:]
            assert [v.data_ptr() for v in bound] == [v.data_ptr() for v in caches.values()]
        results[voice] = maxima
    profile = Path(session.end_profiling())
    events = json.loads(profile.read_text())
    executions = Counter(e["name"] for e in events if e.get("cat") == "Session")
    # A capture/replay run uses the CUDA graph instead of SequentialExecutor.
    assert executions["model_run"] > executions["SequentialExecutor::Execute"] > 0
    return {
        "max_abs_error": results, "node_assignment": dict(placement),
        "model_runs": executions["model_run"],
        "sequential_executions": executions["SequentialExecutor::Execute"],
        "aliased_output_addresses_verified": True,
    }


def scatter_alias_benchmark(repetitions: int):
    """Actual CUDA TensorScatter: hold the write at one token, vary capacity.

    With output aliasing the work is 16*64 FP32 values, not the whole cache.
    Distinct output allocations exercise TensorScatter's full-cache copy.
    The timings are reported rather than imposing hardware-specific limits.
    """
    require_cuda()

    def info(name, dtype, shape):
        return helper.make_tensor_value_info(name, dtype, shape)

    shape = [1, 16, "capacity", 64]
    graph = helper.make_graph([
        helper.make_node("TensorScatter", ["past", "update", "position"], ["present"], axis=2)
    ], "scatter_alias_test", [
        info("past", TensorProto.FLOAT, shape),
        info("update", TensorProto.FLOAT, [1, 16, 1, 64]),
        info("position", TensorProto.INT64, [1]),
    ], [info("present", TensorProto.FLOAT, shape)])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 24)], ir_version=10)
    rows = {}
    for alias in (True, False):
        session = _session(model.SerializeToString(), _session_options())
        for graph_id, capacity in enumerate((256, 8192, 65536)):
            past = _gpu(np.zeros((1, 16, capacity, 64), np.float32))
            update = _gpu(np.ones((1, 16, 1, 64), np.float32))
            position = _gpu(np.array([3], np.int64))
            present = past if alias else ort.OrtValue.ortvalue_from_shape_and_type(
                past.shape(), np.float32, "cuda", 0,
            )
            binding = session.io_binding()
            for name, value in (("past", past), ("update", update), ("position", position)):
                binding.bind_ortvalue_input(name, value)
            binding.bind_ortvalue_output("present", present)
            options = _run_id(graph_id)
            session.run_with_iobinding(binding, options)
            session.run_with_iobinding(binding, options)
            started = time.perf_counter()
            for _ in range(repetitions):
                session.run_with_iobinding(binding, options)
            elapsed_us = (time.perf_counter() - started) * 1e6 / repetitions
            rows.setdefault(capacity, {})["alias_us" if alias else "distinct_us"] = elapsed_us
            assert binding.get_outputs()[0].data_ptr() == present.data_ptr()
        del session, binding
        gc.collect()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-dir", type=Path, help="Keep the ORT profiling JSON in this directory")
    parser.add_argument("--scatter-repetitions", type=int, default=500)
    parser.add_argument("--_cpu-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args._cpu_output is not None:
        cpu_main_probe(pinned_bundle(), args._cpu_output)
        return
    if args.scatter_repetitions <= 0:
        parser.error("--scatter-repetitions must be positive")
    with tempfile.TemporaryDirectory(prefix="gapi-onnx-check-") as temporary:
        profile_dir = args.profile_dir or Path(temporary)
        profile_dir.mkdir(parents=True, exist_ok=True)
        report = validate_main(pinned_bundle(), profile_dir)
    gc.collect()
    report["tensor_scatter_alias"] = scatter_alias_benchmark(args.scatter_repetitions)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
