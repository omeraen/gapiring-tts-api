"""Specialize the pinned FP32 Gapiring Large v2 export for ORT CUDA.

The transformer keeps one set of weights and one graph for both operations:
text-only prefill (sequence length zero) and latent-only decode (text length
zero). Its KV tensors have a fixed runtime capacity, not a growing time
dimension. Binding each TensorScatter output to its corresponding input's
GPU allocation is part of the runtime contract.

Only the graph and additional constants are changed; the original model
bundle is read-only. Converted artifacts are implementation- and
revision-specific and live in a separate, atomically populated cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from filelock import FileLock
from onnx import TensorProto, helper, numpy_helper

from .config import MODEL_REVISION

TRANSFORM_VERSION = 2
LAYERS = 24
HEADS = 16
HEAD_DIM = 64
HIDDEN_DIM = HEADS * HEAD_DIM
LATENT_DIM = 32
MAIN_NAME = "flow_lm_main.onnx"
FLOW_NAME = "flow_lm_flow.onnx"
MAIN_DATA = "flow_lm_main.data"
SOURCE_SHA256 = {
    # Exactly the FP32 blobs of MODEL_REVISION (not a mutable HF branch).
    "bundle.json": "8414bed89acefd9b5ac4404d277d858a38a98360e1e8bd8f25d20a2c9cbcfc07",
    MAIN_NAME: "af61957b94df9118f1141932c43e3e5bfa12eb32e623693e8c44649ffb895510",
    FLOW_NAME: "b6b6b8c7506155038a78d116ab4a8ea650371786780eb1737b115cfceb14e163",
}


def kv_names() -> tuple[str, ...]:
    return tuple(f"state_{i}" for i in range(LAYERS * 3) if i % 3 != 2)


def _require(condition: bool, description: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported Gapiring Large v2 export: {description}")


def _node(op: str, inputs: list[str], output: str, **attrs) -> onnx.NodeProto:
    return helper.make_node(op, inputs, [output], name=f"gapi_cuda/{output}", **attrs)


def _vi(name: str, dtype: int, shape: list[int | str]) -> onnx.ValueInfoProto:
    return helper.make_tensor_value_info(name, dtype, shape)


def _constant(name: str, array: np.ndarray) -> onnx.TensorProto:
    return numpy_helper.from_array(array, name=name)


def _hash_range(path: Path, offset: int = 0, length: int | None = None) -> str:
    """Hash model data without a second allocation of a large weight file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        f.seek(offset)
        while length is None or length > 0:
            part = f.read(8 << 20 if length is None else min(length, 8 << 20))
            if not part:
                _require(length is None, f"truncated model data {path.name}")
                break
            digest.update(part)
            if length is not None:
                length -= len(part)
    return digest.hexdigest()


def _weight_fingerprints(model: onnx.ModelProto, directory: Path,
                         names: set[str] | None = None) -> dict:
    fingerprints = {}
    for tensor in model.graph.initializer:
        if names is not None and tensor.name not in names:
            continue
        if tensor.data_location == TensorProto.EXTERNAL:
            info = {e.key: e.value for e in tensor.external_data}
            _require(info["location"] == MAIN_DATA, "unexpected external weight file")
            offset, length = int(info.get("offset", 0)), int(info["length"])
            _require(offset >= 0 and length == 4 * int(np.prod(tensor.dims)),
                     f"unexpected external weight extent {tensor.name}")
            sha256 = _hash_range(directory / MAIN_DATA, offset, length)
        else:
            raw = tensor.raw_data or numpy_helper.to_array(tensor).tobytes()
            sha256 = hashlib.sha256(raw).hexdigest()
        fingerprints[tensor.name] = {
            "dtype": tensor.data_type, "shape": list(tensor.dims), "sha256": sha256,
        }
    return fingerprints


def _verify_weights(destination: Path, expected: dict) -> dict:
    transformed = onnx.load(destination, load_external_data=False)
    actual = _weight_fingerprints(transformed, destination.parent, set(expected))
    _require(actual == expected, f"{destination.name}: transformed model weights differ")
    sha256 = hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()
    return {"count": len(expected), "sha256": sha256}


def _get_node(nodes: dict[str, onnx.NodeProto], name: str, op: str) -> onnx.NodeProto:
    node = nodes.get(name)
    _require(node is not None and node.op_type == op and not node.domain, f"{name}: expected {op}")
    return node


def convert_main(source: Path, destination: Path) -> dict:
    """Convert Main from a bundle already verified by _verify_source."""
    model = onnx.load(source)
    graph = model.graph
    original = {node.name: node for node in graph.node}
    _require(len(original) == len(graph.node), "non-unique ONNX node names")
    expected_weights = _weight_fingerprints(model, source.parent)
    nodes = []
    constants: list[onnx.TensorProto] = []

    def add_i64(name: str, value) -> None:
        constants.append(_constant(name, np.asarray(value, dtype=np.int64)))

    def add_fp32(name: str, value) -> None:
        constants.append(_constant(name, np.asarray(value, dtype=np.float32)))

    def add(op: str, inputs: list[str], output: str, **attrs) -> None:
        nodes.append(_node(op, inputs, output, **attrs))

    def keep(name: str, op: str, replacement_input: tuple[int, str] | None = None) -> onnx.NodeProto:
        n = _get_node(original, name, op)
        if replacement_input is not None:
            idx, value = replacement_input
            n.input[idx] = value
        nodes.append(n)
        return n

    # Preserve the NaN BOS substitution and exact input projection weights.
    keep("/IsNaN", "IsNaN")
    keep("/Where", "Where")
    keep("/input_linear/MatMul", "MatMul")
    keep("/Concat", "Concat")

    add_i64("gapi_cuda/qkv_shape", [1, -1, 3, HEADS, HEAD_DIM])
    add_i64("gapi_cuda/hidden_shape", [1, -1, HIDDEN_DIM])
    add_i64("gapi_cuda/zero", 0)
    add_i64("gapi_cuda/one_index", 1)
    add_i64("gapi_cuda/two", 2)
    add_i64("gapi_cuda/last", -1)
    add_i64("gapi_cuda/one", [1])
    add_i64("gapi_cuda/last_axis", [-1])

    # The original rotary frequency vector is exp(-log(10000)*2*j/64).
    # Keep its precise exported float32 constant and FP32 operation order.
    rope_exponent = (
        np.arange(HEAD_DIM // 2, dtype=np.float32)
        * (np.float32(1 / HEAD_DIM) * np.float32(-18.420681))
    )
    add_fp32("gapi_cuda/rope_exponent", rope_exponent)
    add("Exp", ["gapi_cuda/rope_exponent"], "gapi_cuda/rope_frequency")
    add("Add", ["position", "query_offsets"], "gapi_cuda/positions")
    add("Gather", ["gapi_cuda/positions", "gapi_cuda/last"], "gapi_cuda/last_position", axis=1)
    add("Add", ["gapi_cuda/last_position", "gapi_cuda/one"], "out_position")
    add("Cast", ["gapi_cuda/positions"], "gapi_cuda/positions_f32", to=TensorProto.FLOAT)
    add("Unsqueeze", ["gapi_cuda/positions_f32", "gapi_cuda/last_axis"], "gapi_cuda/positions_col")
    add("Mul", ["gapi_cuda/positions_col", "gapi_cuda/rope_frequency"], "gapi_cuda/phase")
    add("Cos", ["gapi_cuda/phase"], "gapi_cuda/cos")
    add("Sin", ["gapi_cuda/phase"], "gapi_cuda/sin")
    for layer in range(LAYERS):
        p = f"/transformer/layers.{layer}"
        a = p + "/self_attn"
        qkv = f"gapi_cuda/layer{layer}"
        keep(p + "/norm1/LayerNormalization", "LayerNormalization")
        proj = keep(a + "/in_proj/MatMul", "MatMul")
        add("Reshape", [proj.output[0], "gapi_cuda/qkv_shape"], qkv + "/qkv_reshaped")
        add("Transpose", [qkv + "/qkv_reshaped"], qkv + "/qkv_transposed", perm=[2, 0, 3, 1, 4])
        for name, index in (("q", "zero"), ("k", "one_index"), ("v", "two")):
            add("Gather", [qkv + "/qkv_transposed", "gapi_cuda/" + index], qkv + "/" + name, axis=0)
        for name in ("q", "k"):
            add(
                "RotaryEmbedding",
                [qkv + "/" + name, "gapi_cuda/cos", "gapi_cuda/sin"],
                qkv + "/" + name + "_rotary",
                interleaved=1,
            )
        k, v = f"out_state_{3 * layer}", f"out_state_{3 * layer + 1}"
        add("TensorScatter", [f"state_{3 * layer}", qkv + "/k_rotary", "position"], k, axis=2)
        add("TensorScatter", [f"state_{3 * layer + 1}", qkv + "/v", "position"], v, axis=2)
        # Opset 24 external-cache mode: nonpad_kv_seqlen makes the causal
        # boundary the end of the valid prefix (not the padded capacity).
        add(
            "Attention",
            [qkv + "/q_rotary", k, v, "", "", "", "out_position"],
            qkv + "/attention",
            is_causal=1,
            scale=float(1 / np.sqrt(HEAD_DIM)),
        )
        add("Transpose", [qkv + "/attention"], qkv + "/attention_bshd", perm=[0, 2, 1, 3])
        add("Reshape", [qkv + "/attention_bshd", "gapi_cuda/hidden_shape"], qkv + "/attention_bsd")
        keep(a + "/out_proj/MatMul", "MatMul", (0, qkv + "/attention_bsd"))
        keep(p + "/Cast", "Cast")
        keep(p + "/Add", "Add")
        keep(p + "/norm2/LayerNormalization", "LayerNormalization")
        linear = keep(p + "/linear1/MatMul", "MatMul")
        add("Gelu", [linear.output[0]], qkv + "/gelu", approximate="tanh")
        keep(p + "/linear2/MatMul", "MatMul", (0, qkv + "/gelu"))
        keep(p + "/Cast_1", "Cast")
        keep(p + "/Add_3", "Add")

    norm = keep("/out_norm/LayerNormalization", "LayerNormalization")
    # Original Slice(-len(sequence)) + Gather(-1) always selects the
    # last token (also when sequence is empty and this is a prefill).
    # Remove the unnecessary dynamic Shape/Slice from the decode.
    add("Gather", [norm.output[0], "gapi_cuda/last"], "conditioning", axis=1)
    keep("/out_eos/Gemm", "Gemm")

    del graph.node[:]
    graph.node.extend(nodes)
    del graph.value_info[:]
    graph.initializer.extend(constants)
    del graph.input[:]
    graph.input.extend((
        _vi("sequence", TensorProto.FLOAT, [1, "audio_tokens", LATENT_DIM]),
        _vi("text_embeddings", TensorProto.FLOAT, [1, "text_tokens", HIDDEN_DIM]),
        _vi("position", TensorProto.INT64, [1]),
        _vi("query_offsets", TensorProto.INT64, [1, "query_tokens"]),
        *(_vi(name, TensorProto.FLOAT, [1, HEADS, "capacity", HEAD_DIM]) for name in kv_names()),
    ))
    del graph.output[:]
    graph.output.extend((
        _vi("conditioning", TensorProto.FLOAT, [1, HIDDEN_DIM]),
        _vi("eos_logit", TensorProto.FLOAT, [1, 1]),
        _vi("out_position", TensorProto.INT64, [1]),
        *(_vi("out_" + name, TensorProto.FLOAT, [1, HEADS, "capacity", HEAD_DIM]) for name in kv_names()),
    ))
    model.opset_import[0].version = 24
    model.producer_name = "gapi_tts.onnx_graph"
    model.producer_version = str(TRANSFORM_VERSION)
    # Keep all weight values byte-for-byte. External data avoids a second
    # ~1.2GB protobuf serialization in memory and allows ORT mmap loading.
    onnx.save_model(model, destination, save_as_external_data=True,
                    all_tensors_to_one_file=True, location=MAIN_DATA, size_threshold=1024)
    onnx.checker.check_model(str(destination))
    return _verify_weights(destination, expected_weights)


def convert_flow(source: Path, destination: Path, meta: dict) -> dict:
    """One-step Flow sampler: output the latent, not the derivative."""
    _require(meta["lsd_steps"] == 1 and meta["latent_dim"] == LATENT_DIM, "Flow sampler step count")
    model = onnx.load(source)
    graph = model.graph
    _require(
        [i.name for i in graph.input] == ["c", "s", "t", "x"]
        and [o.name for o in graph.output] == ["flow_dir"],
        "Flow input/output signature",
    )
    _require(all(t.data_type == TensorProto.FLOAT for t in graph.initializer), "non-FP32 Flow weight")
    expected_weights = _weight_fingerprints(model, source.parent)
    inputs = [graph.input[0], graph.input[3]]
    del graph.input[:]
    graph.input.extend(inputs)
    graph.initializer.extend((
        _constant("s", np.zeros((1, 1), dtype=np.float32)),
        _constant("t", np.ones((1, 1), dtype=np.float32)),
    ))
    graph.node.append(_node("Add", ["x", "flow_dir"], "latent"))
    graph.output[0].name = "latent"
    model.producer_name = "gapi_tts.onnx_graph"
    model.producer_version = str(TRANSFORM_VERSION)
    onnx.checker.check_model(model)
    onnx.save_model(model, destination)
    return _verify_weights(destination, expected_weights)


def _cache_root() -> Path:
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    return hf_home.expanduser() / "gapi_tts_cuda"


def _source_identity(bundle: Path, revision: str) -> dict:
    _require(revision == MODEL_REVISION, f"revision {revision!r}")
    files = {}
    for name in ("bundle.json", MAIN_NAME, FLOW_NAME):
        p = bundle / name
        st = p.stat()
        files[name] = {
            # The immutable HF blob name is its object hash. For local
            # copies, size and mtime provide cache invalidation.
            "blob": p.resolve().name,
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
        }
    return {"revision": revision, "version": TRANSFORM_VERSION, "onnx": onnx.__version__,
            "ort": ort.__version__, "files": files}


def _verify_source(bundle: Path) -> None:
    # Only on a new conversion, not on every service startup. Validate
    # against the pinned revision even when the bundle is a local copy.
    for name, sha256 in SOURCE_SHA256.items():
        _require(_hash_range(bundle / name) == sha256,
                 f"{name}: SHA-256 differs from the pinned FP32 revision")


def _artifact_stat(path: Path) -> dict:
    st = path.stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _cache_valid(directory: Path, identity: dict) -> bool:
    try:
        metadata = json.loads((directory / "conversion.json").read_text())
        return metadata["source"] == identity and all(
            metadata["artifacts"][name]["size"] > 0
            and _artifact_stat(directory / name) == metadata["artifacts"][name]
            for name in (MAIN_NAME, MAIN_DATA, FLOW_NAME)
        ) and all(
            metadata["weights"][name]["count"] > 0
            and len(metadata["weights"][name]["sha256"]) == 64
            for name in (MAIN_NAME, FLOW_NAME)
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def prepare_optimized_models(bundle: str | Path, *, revision: str = MODEL_REVISION,
                             cache_root: Path | None = None) -> Path:
    """Create/reuse a specialized graph set without mutating *bundle*."""
    bundle = Path(bundle)
    identity = _source_identity(bundle, revision)
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    parent = (cache_root or _cache_root()) / revision
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / f"v{TRANSFORM_VERSION}-{digest}"
    with FileLock(str(parent / f"{target.name}.lock")):
        if _cache_valid(target, identity):
            return target
        # Both converters rely on the pinned export. Its detailed topology
        # is checked by tests/test_model_compatibility.py, not at runtime.
        _verify_source(bundle)
        meta = json.loads((bundle / "bundle.json").read_text())
        _require(meta["schema"] == "gapiring-v2" and meta["conditioning_dim"] == HIDDEN_DIM,
                 "bundle schema/conditioning dimension")
        with tempfile.TemporaryDirectory(dir=parent, prefix=f".{target.name}-") as temp:
            staging = Path(temp)
            weights = {
                MAIN_NAME: convert_main(bundle / MAIN_NAME, staging / MAIN_NAME),
                FLOW_NAME: convert_flow(bundle / FLOW_NAME, staging / FLOW_NAME, meta),
            }
            _require(identity == _source_identity(bundle, revision), "source changed during conversion")
            metadata = {
                "source": identity,
                "artifacts": {n: _artifact_stat(staging / n) for n in (MAIN_NAME, MAIN_DATA, FLOW_NAME)},
                "weights": weights,
            }
            (staging / "conversion.json").write_text(json.dumps(metadata, indent=2) + "\n")
            # An incomplete or corrupted previously generated cache entry
            # can be safely replaced. The original HF blobs are untouched.
            if target.exists():
                shutil.rmtree(target)
            staging.rename(target)
        return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Original Gapiring Large v2 FP32 bundle")
    parser.add_argument("--cache-root", type=Path)
    args = parser.parse_args()
    print(prepare_optimized_models(args.bundle, cache_root=args.cache_root))
