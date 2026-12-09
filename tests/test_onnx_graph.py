"""CPU-only transformer/cache contract tests; GPU comparisons use validate_onnx_graph."""

from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from gapi_tts import onnx_graph as graph


def _fake_flow(path):
    """Small FP32 export with exactly the original c,s,t,x ABI."""
    def vi(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    weight = numpy_helper.from_array(np.full((1, 32), 2.0, np.float32), "weight")
    nodes = [
        helper.make_node("Mul", ["x", "weight"], ["weighted"]),
        helper.make_node("Add", ["weighted", "s"], ["shifted"]),
        helper.make_node("Add", ["shifted", "t"], ["flow_dir"]),
    ]
    model = helper.make_model(helper.make_graph(
        nodes, "test-flow",
        [vi("c", [1, 1024]), vi("s", [1, 1]), vi("t", [1, 1]), vi("x", [1, 32])],
        [vi("flow_dir", [1, 32])], [weight],
    ), opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.save_model(model, path)


def test_fused_flow_preserves_weights_and_one_step_semantics(tmp_path):
    source, converted = tmp_path / "original.onnx", tmp_path / "converted.onnx"
    _fake_flow(source)
    original_bytes = source.read_bytes()
    fingerprint = graph.convert_flow(source, converted, {"lsd_steps": 1, "latent_dim": 32})
    assert source.read_bytes() == original_bytes
    assert fingerprint["count"] == 1
    assert len(fingerprint["sha256"]) == 64

    model = onnx.load(converted)
    assert [i.name for i in model.graph.input] == ["c", "x"]
    assert [o.name for o in model.graph.output] == ["latent"]
    weights = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    np.testing.assert_array_equal(weights["s"], np.zeros((1, 1), np.float32))
    np.testing.assert_array_equal(weights["t"], np.ones((1, 1), np.float32))
    np.testing.assert_array_equal(weights["weight"], np.full((1, 32), 2.0, np.float32))
    session = ort.InferenceSession(str(converted), providers=["CPUExecutionProvider"])
    noise = np.random.default_rng(42).normal(size=(1, 32)).astype(np.float32)
    (latent,) = session.run(None, {"c": np.zeros((1, 1024), np.float32), "x": noise})
    np.testing.assert_array_equal(latent, noise + (noise * np.float32(2.0) + np.float32(1.0)))
    with pytest.raises(ValueError, match="step count"):
        graph.convert_flow(source, converted, {"lsd_steps": 2, "latent_dim": 32})


def test_weight_verification_checks_external_bytes(tmp_path):
    source = tmp_path / "original.onnx"
    _fake_flow(source)
    model = onnx.load(source)
    expected = graph._weight_fingerprints(model, tmp_path)
    destination = tmp_path / "converted.onnx"
    onnx.save_model(model, destination, save_as_external_data=True, all_tensors_to_one_file=True,
                    location=graph.MAIN_DATA, size_threshold=0)
    assert graph._verify_weights(destination, expected)["count"] == 1
    path = tmp_path / graph.MAIN_DATA
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match="weights differ"):
        graph._verify_weights(destination, expected)


@pytest.fixture
def graph_source(tmp_path, monkeypatch):
    source = tmp_path / "original"
    source.mkdir()
    (source / "bundle.json").write_text(json.dumps({
        "schema": "gapiring-v2", "conditioning_dim": 1024, "flow_lm_state_manifest": [],
    }))
    (source / graph.MAIN_NAME).write_bytes(b"main-weights")
    (source / graph.FLOW_NAME).write_bytes(b"flow-weights")
    originals = {p.name: p.read_bytes() for p in source.iterdir()}
    monkeypatch.setattr(graph, "SOURCE_SHA256", {
        n: hashlib.sha256(v).hexdigest() for n, v in originals.items()
    })
    calls = []
    fingerprint = {"count": 1, "sha256": "0" * 64}

    def main(src, dst):
        calls.append(src.name)
        dst.write_bytes(b"new_main")
        (dst.parent / graph.MAIN_DATA).write_bytes(b"new_weights")
        return fingerprint

    def flow(src, dst, meta):
        calls.append(src.name)
        dst.write_bytes(b"new_flow")
        return fingerprint

    monkeypatch.setattr(graph, "convert_main", main)
    monkeypatch.setattr(graph, "convert_flow", flow)
    return source, originals, calls


def test_model_cache_is_versioned_reused_and_rebuilt_atomically(tmp_path, graph_source):
    source, originals, calls = graph_source
    cache = tmp_path / "cache"
    result = graph.prepare_optimized_models(source, cache_root=cache)
    assert result.parent == cache / graph.MODEL_REVISION
    assert result.name.startswith(f"v{graph.TRANSFORM_VERSION}-")
    assert calls == [graph.MAIN_NAME, graph.FLOW_NAME]
    assert graph.prepare_optimized_models(source, cache_root=cache) == result
    assert calls == [graph.MAIN_NAME, graph.FLOW_NAME]
    # Same-size corruption is also detected via the artifact's mtime.
    artifact = result / graph.MAIN_DATA
    artifact.write_bytes(b"bad_weights")
    assert graph.prepare_optimized_models(source, cache_root=cache) == result
    assert calls == [graph.MAIN_NAME, graph.FLOW_NAME] * 2
    assert artifact.read_bytes() == b"new_weights"
    assert {p.name: p.read_bytes() for p in source.iterdir()} == originals
    with pytest.raises(ValueError, match="revision"):
        graph.prepare_optimized_models(source, cache_root=cache, revision="main")
    assert calls == [graph.MAIN_NAME, graph.FLOW_NAME] * 2


@pytest.mark.parametrize("modified", ["bundle.json", graph.MAIN_NAME, graph.FLOW_NAME])
def test_model_cache_rejects_source_hash_mismatch(tmp_path, graph_source, modified):
    source, _, calls = graph_source
    (source / modified).write_bytes(b"changed")
    with pytest.raises(ValueError, match=rf"{re.escape(modified)}: SHA-256 differs"):
        graph.prepare_optimized_models(source, cache_root=tmp_path / "cache")
    assert not calls
