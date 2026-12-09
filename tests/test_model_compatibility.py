"""Check the source topology assumed by the pinned Main graph converter."""

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
from huggingface_hub import try_to_load_from_cache
from onnx import TensorProto, helper, numpy_helper

from gapi_tts import onnx_graph as graph
from gapi_tts.config import MODEL_REPO, MODEL_REVISION, MODEL_VARIANT


@pytest.mark.integration
def test_pinned_main_model_compatibility():
    bundle_json = try_to_load_from_cache(MODEL_REPO, f"{MODEL_VARIANT}/bundle.json", revision=MODEL_REVISION)
    if not isinstance(bundle_json, str):
        pytest.skip("The pinned FP32 model is not in the local HF cache")
    bundle = Path(bundle_json).parent
    if not all((bundle / name).is_file() for name in graph.SOURCE_SHA256):
        pytest.skip("The pinned FP32 bundle is incomplete in the local HF cache")

    graph._verify_source(bundle)
    manifest = json.loads((bundle / "bundle.json").read_text())["flow_lm_state_manifest"]
    model = onnx.load(bundle / graph.MAIN_NAME, load_external_data=False)

    assert [(o.domain, o.version) for o in model.opset_import] == [("", 17)]
    assert len(manifest) == graph.LAYERS * 3
    for i, entry in enumerate(manifest):
        layer, role = divmod(i, 3)
        expected = {
            "input_name": f"state_{i}",
            "output_name": f"out_state_{i}",
            "module": f"transformer.layers.{layer}.self_attn",
            "key": ("k", "v", "pos")[role],
            "shape": [1] if role == 2 else [1, graph.HEADS, 0, graph.HEAD_DIM],
            "dtype": "int64" if role == 2 else "float32",
        }
        assert {key: entry[key] for key in expected} == expected, f"state manifest entry {i}"

    assert [i.name for i in model.graph.input] == ["sequence", "text_embeddings", *(e["input_name"] for e in manifest)]
    assert [o.name for o in model.graph.output] == ["conditioning", "eos_logit", *(e["output_name"] for e in manifest)]
    assert all(t.data_type == TensorProto.FLOAT for t in model.graph.initializer)
    nodes = {node.name: node for node in model.graph.node}
    assert len(nodes) == len(model.graph.node)
    producers = {output: n for n in nodes.values() for output in n.output}

    def node(name, op):
        return graph._get_node(nodes, name, op)

    def attrs(n):
        return {a.name: helper.get_attribute_value(a) for a in n.attribute}

    def check_constant(output, value):
        n = producers[output]
        assert n.op_type == "Constant" and not n.domain, n.name
        assert np.array_equal(numpy_helper.to_array(attrs(n)["value"]), value), n.name

    check_constant(node("/Gather_1", "Gather").input[1], np.int64(-1))
    for layer in range(graph.LAYERS):
        p = f"/transformer/layers.{layer}"
        a = p + "/self_attn"

        # Interleaved real/imaginary RoPE, angle scale and causal mask.
        # Constant node numbers differ in layer zero due to exporter CSE.
        check_constant(node(a + "/Mul", "Mul").input[1], np.float32(-18.420681))
        where = node(a + "/Where", "Where")
        check_constant(where.input[1], np.array([0.0], np.float32))
        check_constant(where.input[2], np.array([-np.inf], np.float32))
        qkv_shape = node(a + "/Concat", "Concat")
        for name, dim in zip(qkv_shape.input[-3:], (3, graph.HEADS, graph.HEAD_DIM), strict=True):
            check_constant(name, np.array([dim], np.int64))
        q = node(a + "/Gather_7", "Gather")
        k = node(a + "/Gather_9", "Gather")
        assert attrs(q)["axis"] == attrs(k)["axis"] == 4, f"{a}: RoPE layout"
        for suffix, index in (("/Gather_7", 0), ("/Gather_8", 1), ("/Gather_9", 0), ("/Gather_10", 1)):
            check_constant(node(a + suffix, "Gather").input[1], np.int64(index))
        assert node(a + "/Concat_7", "Concat").output[0] == f"out_state_{3 * layer}"
        assert node(a + "/Concat_8", "Concat").output[0] == f"out_state_{3 * layer + 1}"
        assert attrs(node(a + "/Softmax", "Softmax"))["axis"] == -1, f"{a}: attention softmax"

        # All FFNs use the same tanh approximation, not exact erf-GELU.
        for suffix, value in (("/Constant", 0.044715), ("/Constant_1", 0.7978846),
                              ("/Constant_2", 1.0), ("/Constant_3", 0.5)):
            n = node(p + suffix, "Constant")
            assert np.array_equal(numpy_helper.to_array(attrs(n)["value"]), np.float32(value)), n.name
        assert node(p + "/Tanh", "Tanh").output[0] in node(p + "/Add_2", "Add").input, f"{p}: GELU graph"
