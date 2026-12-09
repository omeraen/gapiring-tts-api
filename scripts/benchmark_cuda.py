"""Benchmark the static-cache FP32 CUDA Graph engine on one free GPU.

Each trial uses a fresh process; profiling, GPU-memory queries and reporting
are not in the timed path. Stop the service before running.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from bisect import bisect_left
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path

import gapiring
import numpy as np
import onnxruntime as ort
from gapiring.engine import tags_for

from gapi_tts.config import MODEL_PRECISION, MODEL_REPO, MODEL_REVISION, MODEL_VARIANT
from gapi_tts.cuda_runtime import CudaGraphPocketONNX


TEXT = "Assalomu alaykum, bu ovoz sinovi."
SEED = 42
TEMPERATURE = 0.3


def pinned_bundle() -> Path:
    if gapiring.REPO != MODEL_REPO:
        raise RuntimeError(f"Only the original repo {MODEL_REPO} is supported")
    return gapiring.fetch(MODEL_VARIANT, precision=MODEL_PRECISION, revision=MODEL_REVISION) / MODEL_VARIANT


def process_vram_mib() -> int:
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        text=True,
    )
    return sum(
        int(memory.strip())
        for row in rows.splitlines()
        if row
        for pid, memory in [row.split(",")]
        if int(pid) == os.getpid()
    )


def gpu_info() -> str:
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,temperature.gpu,clocks.max.graphics,clocks.max.memory",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()


def sessions(model) -> dict:
    return {name: getattr(model, name) for name in ("text_cond", "main", "flow", "dec")}


def assignments(model) -> dict:
    """Counts before Memcpy insertion; use profiles for executed node counts."""
    return {
        name: dict(
            Counter(
                group.ep_name
                for group in session.get_provider_graph_assignment_info()
                for _ in group.get_nodes()
            )
        )
        for name, session in sessions(model).items()
    }


@contextmanager
def decode_timer(model):
    """Wall-clock times for Main and Flow; includes final Main-only EOS.

    Excludes text/voice prefill and Mimi Decoder. Since both sessions use a
    shared asynchronous stream, a Main synchronization can wait for queued
    Flow work. Main+Flow wall time is the principal per-step metric.
    """
    times = {"main": [], "flow": []}
    originals = []

    def wrap(name, series):
        original = getattr(model, name)
        originals.append((name, original))

        def timed(*args, **kwargs):
            start = time.perf_counter()
            result = original(*args, **kwargs)
            times[series].append(1000 * (time.perf_counter() - start))
            return result

        setattr(model, name, timed)

    try:
        wrap("_decode_step", "main")
        wrap("_sample", "flow")
        yield times
    finally:
        for name, original in reversed(originals):
            setattr(model, name, original)


def measure(model, voice: str, cold: bool, rep: int) -> dict:
    tags = tags_for("assistant", "warm")
    with decode_timer(model) as times:
        started = time.perf_counter()
        chunks = []
        with closing(model.stream(TEXT, tags, voice, seed=SEED, temperature=TEMPERATURE)) as stream:
            for chunk in stream:
                if not chunks:
                    ttfa_ms = 1000 * (time.perf_counter() - started)
                chunks.append(chunk)
        total_ms = 1000 * (time.perf_counter() - started)
    if not chunks:
        raise RuntimeError("Empty audio")
    audio = np.concatenate(chunks)
    if audio.dtype != np.float32 or not np.isfinite(audio).all() or not np.any(audio):
        raise RuntimeError("Invalid audio")
    seconds = len(audio) / model.meta["sample_rate"]
    frames = len(audio) // model.meta["samples_per_frame"]
    return {
        "voice": voice, "cold": cold, "rep": rep, "ttfa_ms": ttfa_ms,
        "total_ms": total_ms, "audio_seconds": seconds, "speed": seconds / (total_ms / 1000),
        "frames": frames, "chunks": len(chunks),
        "main_decode_ms": statistics.mean(times["main"]),
        "flow_ms": statistics.mean(times["flow"]),
        "decode_step_ms": sum(map(sum, times.values())) / frames,
        "main_share": sum(times["main"]) / total_ms,
        "process_vram_mib": process_vram_mib(),
    }


def trial(repeats: int) -> dict:
    device_before = gpu_info()
    started = time.perf_counter()
    bundle = pinned_bundle()
    fetch_ms = 1000 * (time.perf_counter() - started)
    started = time.perf_counter()
    model = CudaGraphPocketONNX(bundle)
    load_ms = 1000 * (time.perf_counter() - started)
    try:
        loaded_vram = process_vram_mib()
        assignment = assignments(model)
        # Deliberately do not call production warmup before these cold
        # measurements. Identical first full requests warm both voices/Mimi
        # before hot measurements; this is separate from production readiness.
        cold = [measure(model, voice, True, 0) for voice in gapiring.VOICES]
        hot = [
            measure(model, voice, False, rep)
            for rep in range(repeats)
            for voice in gapiring.VOICES
        ]
        return {
            "fetch_cached_ms": fetch_ms, "load_ms": load_ms,
            "load_plus_first_requests_ms": load_ms + sum(record["total_ms"] for record in cold),
            "process_vram_loaded_mib": loaded_vram, "process_vram_warmed_mib": process_vram_mib(),
            "assignments": assignment, "records": cold + hot,
            "environment": {
                "ort": ort.__version__, "cuda_version": getattr(ort, "cuda_version", None),
                "gpu_before": device_before, "gpu_after": gpu_info(), "model_revision": MODEL_REVISION,
            },
        }
    finally:
        model.close()


def profile_counts(path: Path) -> dict:
    events = json.loads(path.read_text())
    nodes = {
        event["name"]: event["args"]
        for event in events
        if event.get("cat") == "Node" and "provider" in event.get("args", {})
    }
    counts = Counter(node["provider"] for node in nodes.values())
    counts["Memcpy_nodes"] = sum("memcpy" in node.get("op_name", "").lower() for node in nodes.values())
    graph_events = Counter(
        event["name"] for event in events
        if "graph" in event["name"].lower()
        and any(word in event["name"].lower() for word in ("capture", "replay", "launch"))
    )
    runs = [event for event in events if event.get("name") == "model_run"]
    node_times = sorted(event["ts"] for event in events if event.get("cat") == "Node" and "ts" in event)
    node_runs = sum(
        bisect_left(node_times, run["ts"]) < bisect_left(node_times, run["ts"] + run["dur"] + 1)
        for run in runs
    )
    return {
        "path": str(path), "unique_counts": dict(counts), "cuda_graph_events": dict(graph_events),
        "model_runs": len(runs), "model_runs_with_node_events": node_runs,
        "model_runs_without_node_events": len(runs) - node_runs,
    }


def profile_trial(directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    model = CudaGraphPocketONNX(pinned_bundle(), profile_dir=directory)
    # Enough iterations to include CUDA Graph capture and replay, without
    # giant per-node ORT JSON profiles of full synthesis.
    try:
        with closing(model.stream(TEXT, tags_for("assistant", "warm"), "f1", seed=SEED,
                                  temperature=TEMPERATURE)) as stream:
            for _ in range(3):
                next(stream)
    finally:
        model.close()
    return {name: profile_counts(path) for name, path in model.profiles.items()}


def graph_log_counts(path: Path):
    source = path.read_text()
    graph_ids = Counter(re.findall(
        r"Replaying the captured CUDAExecutionProvider graph[^\n]*graph annotation id: ([0-9]+)", source
    ))
    return {
        "path": str(path),
        "capture_messages": source.count("Capturing the cuda graph"),
        "replay_messages": source.count("Replaying the captured CUDAExecutionProvider graph"),
        "replays_by_graph_id": dict(graph_ids),
    }


def readiness() -> dict:
    # Separate process: production startup includes actual warmup and any
    # cache setup, not the above synthetic cold-request warmup.
    from gapi_tts.synthesis import Synthesizer

    started = time.perf_counter()
    synth = Synthesizer.load()
    try:
        return {"startup_readiness_ms": 1000 * (time.perf_counter() - started), "vram_mib": process_vram_mib()}
    finally:
        synth.close()


def summarize(trials: list[dict]) -> dict:
    result = {
        key: statistics.median(record[key] for record in trials)
        for key in ("load_ms", "load_plus_first_requests_ms", "process_vram_warmed_mib")
    }
    for voice in (*gapiring.VOICES, "both"):
        cold = [r for trial in trials for r in trial["records"] if (r["voice"] == voice or voice == "both") and r["cold"]]
        hot = [r for trial in trials for r in trial["records"] if (r["voice"] == voice or voice == "both") and not r["cold"]]
        result[voice] = {
            "cold_ttfa_ms": statistics.median(r["ttfa_ms"] for r in cold),
            "cold_total_ms": statistics.median(r["total_ms"] for r in cold),
            **{
                key: statistics.median(r[key] for r in hot)
                for key in ("ttfa_ms", "total_ms", "audio_seconds", "speed", "frames",
                            "main_decode_ms", "decode_step_ms", "main_share")
            },
        }
    return result


def print_table(records: dict) -> None:
    summary = records["summary"]
    print("\n| Metric | Value |\n|---|---:|", file=sys.stderr)

    def row(label, value):
        print(f"| {label} | {value:.2f} |", file=sys.stderr)

    row("Load + 2 cold requests, ms", summary["load_plus_first_requests_ms"])
    row("Post-synthesis VRAM, MiB", summary["process_vram_warmed_mib"])
    for voice in (*gapiring.VOICES, "both"):
        for key, label in (
            ("cold_ttfa_ms", "Cold TTFA, ms"), ("ttfa_ms", "Hot TTFA, ms"),
            ("main_decode_ms", "Main decode, ms"), ("decode_step_ms", "Main+Flow step, ms"),
            ("total_ms", "Hot synthesis, ms"), ("speed", "Realtime speed ×"),
            ("audio_seconds", "Audio, s"), ("frames", "Audio frames"),
        ):
            row(f"{voice} {label}", summary[voice][key])
    if "readiness" in records:
        row("Production readiness, ms", records["readiness"]["startup_readiness_ms"])
    if "profile" in records:
        for key in ("CPUExecutionProvider", "CUDAExecutionProvider", "Memcpy_nodes"):
            row(f"Main profiled {key}", records["profile"]["main"]["unique_counts"].get(key, 0))
            row(f"All sessions profiled {key}", records["profile_totals"].get(key, 0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5, help="hot synthesis repeats per voice per trial")
    parser.add_argument("--trials", type=int, default=3, help="fresh processes per measurement")
    parser.add_argument("--output", type=Path, help="write raw results and summaries to JSON")
    parser.add_argument("--profile-dir", type=Path, help="optional separate ORT profiling runs and logs")
    parser.add_argument("--readiness", action="store_true", help="also measure actual startup with service warmup")
    parser.add_argument("--_child", choices=("trial", "profile", "readiness"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.repeats, args.trials) < 1:
        parser.error("repeats and trials must be positive")
    if args._child:
        if args.output is None or (args._child == "profile" and args.profile_dir is None):
            parser.error("internal worker requires output and, for profiling, profile directory")
        if args._child == "trial":
            result = trial(args.repeats)
        elif args._child == "profile":
            result = profile_trial(args.profile_dir)
        else:
            result = readiness()
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        return
    records = {"trials": []}
    with tempfile.TemporaryDirectory(prefix="gapi-benchmark-") as tmp:
        worker_output = Path(tmp) / "result.json"

        def run(phase):
            command = [
                sys.executable, "-m", "scripts.benchmark_cuda", "--_child", phase,
                "--repeats", str(args.repeats), "--output", str(worker_output),
            ]
            if phase == "profile":
                profile_dir = args.profile_dir.resolve()
                profile_dir.mkdir(parents=True, exist_ok=True)
                command += ["--profile-dir", str(profile_dir)]
                with (profile_dir / "ort.log").open("w") as log:
                    subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
            else:
                subprocess.run(command, check=True, stdout=sys.stderr)
            return json.loads(worker_output.read_text())

        for index in range(args.trials):
            print(f"Trial {index + 1}/{args.trials}", file=sys.stderr, flush=True)
            records["trials"].append(run("trial"))
        records["summary"] = summarize(records["trials"])
        if args.readiness:
            readiness_trials = [run("readiness") for _ in range(args.trials)]
            records["readiness"] = {
                key: statistics.median(trial[key] for trial in readiness_trials)
                for key in readiness_trials[0]
            }
            records["readiness_trials"] = readiness_trials
        if args.profile_dir:
            records["profile"] = run("profile")
            totals = Counter()
            for session in records["profile"].values():
                totals.update(session["unique_counts"])
            records["profile_totals"] = dict(totals)
            records["graph_log"] = graph_log_counts(args.profile_dir.resolve() / "ort.log")
            assert records["graph_log"]["capture_messages"] >= 2, "No native Main/Flow capture evidence"
            assert records["graph_log"]["replay_messages"] > 0, "No native CUDA Graph replay evidence"
            ids = records["graph_log"]["replays_by_graph_id"]
            assert ids.get("0", 0) > 0 and any(int(graph_id) > 0 for graph_id in ids), (
                "Expected replay of both the Flow graph and the Main KV-capacity graph"
            )
            for name in ("main", "flow"):
                assert records["profile"][name]["model_runs_without_node_events"] > 0, (
                    f"{name}: profiling did not show CUDA Graph replay"
                )
    print_table(records)
    report = {
        "text": TEXT, "role": "assistant", "manner": "warm", "seed": SEED,
        "temperature": TEMPERATURE, "results": records,
        "profile_note": "Unique executed node names per session (CUDA counts include Memcpy kernels). "
                        "CUDA Graph replay may not emit per-node events; profile runs use the first three chunks.",
    }
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
