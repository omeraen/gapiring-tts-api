"""The heavy tests run explicitly on a free CUDA device, not with HTTP service."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from scripts.benchmark_cuda import graph_log_counts, profile_counts
from scripts.validate_cuda import CASES, errors, validate
from scripts.validate_pcm import compare as compare_pcm


def test_fp32_error_metrics():
    reference = np.array([1.0, -1.0, 0.0, 0.0], dtype=np.float32)
    graph = reference + np.float32(0.125)
    assert errors(reference, graph) == {
        "max_abs": 0.125,
        "rms": 0.125,
        "relative_rms": pytest.approx(0.125 * np.sqrt(2)),
    }


def test_pcm_comparison_rejects_checksum_changes():
    case = dict(request={}, fragments=["Salom!"], sha256="a", samples=1920,
                chunk_bytes=[3840], frames=1, main_steps=2, eos_stops=1,
                eos_sha256="b")
    environment = dict(model_revision="rev", ort="1.32.0", cuda_version="13.0", numpy="2.4.6")
    initial = {"environment": environment, "cases": {"f1": case}}
    after = {"environment": environment, "cases": {"f1": {**case, "ttfa_ms": 50}}}
    compare_pcm(initial, after)
    after["cases"]["f1"]["sha256"] = "changed"
    with pytest.raises(AssertionError, match="f1: changed sha256"):
        compare_pcm(initial, after)


def test_profile_counts_unique_nodes_not_invocations(tmp_path):
    path = tmp_path / "profile.json"

    def node(name, provider, op):
        return {"cat": "Node", "name": name, "ts": 5, "args": {"provider": provider, "op_name": op}}

    path.write_text(json.dumps([
        node("mm", "CUDAExecutionProvider", "MatMul"),
        node("mm", "CUDAExecutionProvider", "MatMul"),
        node("copy", "CUDAExecutionProvider", "MemcpyToHost"),
        node("gather", "CPUExecutionProvider", "Gather"),
        {"cat": "Session", "name": "cuda_graph_replay", "args": {}},
        {"cat": "Session", "name": "cuda_graph_replay", "args": {}},
        {"cat": "Session", "name": "model_run", "ts": 1, "dur": 10},
        {"cat": "Session", "name": "model_run", "ts": 20, "dur": 10},
    ]))
    assert profile_counts(path) == {
        "path": str(path),
        "unique_counts": {"CUDAExecutionProvider": 2, "CPUExecutionProvider": 1, "Memcpy_nodes": 1},
        "cuda_graph_events": {"cuda_graph_replay": 2},
        "model_runs": 2, "model_runs_with_node_events": 1, "model_runs_without_node_events": 1,
    }


@pytest.mark.integration
def test_real_cuda_fp32_equivalence():
    if os.environ.get("TTS_TEST_CUDA") != "1":
        pytest.skip("Stop the service, then set TTS_TEST_CUDA=1 for real-model CUDA checks")
    report = validate()
    assert set(report["comparison"]) == set(report["measurements"]["cases"]) == {case.name for case in CASES}


@pytest.mark.integration
def test_real_cuda_graph_capture_and_replay(tmp_path):
    if os.environ.get("TTS_TEST_CUDA") != "1":
        pytest.skip("Stop the service, then set TTS_TEST_CUDA=1 for real-model CUDA checks")
    output, log = tmp_path / "profile.json", tmp_path / "ort.log"
    with log.open("w") as stream:
        subprocess.run([
            sys.executable, "-m", "scripts.benchmark_cuda", "--_child", "profile",
            "--profile-dir", str(tmp_path), "--output", str(output),
        ], check=True, stdout=stream, stderr=subprocess.STDOUT)
    native = graph_log_counts(log)
    assert native["capture_messages"] >= 2
    assert native["replays_by_graph_id"]["0"] > 0
    assert any(int(graph_id) > 0 for graph_id in native["replays_by_graph_id"])
    profiles = json.loads(output.read_text())
    for name in ("main", "flow"):
        assert profiles[name]["model_runs_without_node_events"] > 0
        assert profiles[name]["unique_counts"].get("CPUExecutionProvider", 0) == 0
