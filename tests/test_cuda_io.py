from __future__ import annotations

import ctypes
import itertools
import math
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import onnxruntime as ort
import pytest
from gapiring import _cuda_io as io, engine


class FakeOrtValue:
    pointers = itertools.count(0x10000, 0x10000)
    allocations = {}
    metadata_calls = Counter()

    def __init__(self, array, device, pointer=None):
        self.array = np.asarray(array)
        self.device = device
        self.pointer = next(self.pointers) if pointer is None else pointer
        if pointer is None:
            self.allocations[self.pointer] = self

    @classmethod
    def ortvalue_from_numpy(cls, array, device_type="cpu", device_id=0):
        assert device_id == 0
        assert array.flags.c_contiguous
        return cls(array.copy(), device_type)

    @classmethod
    def ortvalue_from_shape_and_type(cls, shape, element_type, device_type="cpu", device_id=0):
        assert device_id == 0
        return cls(np.zeros(shape, dtype=element_type), device_type)

    @classmethod
    def pointer_view(cls, pointer, shape, dtype, device):
        size = math.prod(shape) * np.dtype(dtype).itemsize
        for owner in cls.allocations.values():
            offset = pointer - owner.pointer
            if owner.device == device and 0 <= offset <= owner.array.nbytes - size:
                array = np.ndarray(shape, dtype=dtype, buffer=owner.array, offset=offset)
                return cls(array, device, pointer)
        raise AssertionError("Raw binding does not refer to a live allocation")

    def data_ptr(self):
        self.metadata_calls["data_ptr"] += 1
        return self.pointer

    def device_name(self):
        self.metadata_calls["device_name"] += 1
        return self.device

    def tensor_size_in_bytes(self):
        self.metadata_calls["tensor_size_in_bytes"] += 1
        return self.array.nbytes

    def shape(self):
        return list(self.array.shape)

    def data_type(self):
        self.metadata_calls["data_type"] += 1
        return {
            np.dtype(np.float32): "tensor(float)",
            np.dtype(np.int64): "tensor(int64)",
            np.dtype(np.bool_): "tensor(bool)",
        }[self.array.dtype]

    def update_inplace(self, array):
        np.copyto(self.array, array)

    def numpy(self):
        assert self.device == "cpu", "Unnecessary GPU -> CPU tensor readback"
        return self.array


def node(name, device, shape=(1,), dtype=np.float32):
    return SimpleNamespace(name=name, device=device, shape=shape, dtype=dtype)


def memory_info(node_arg):
    name = {"cpu": "Cpu", "cuda": "Cuda", "pinned": "CudaPinned"}[node_arg.device]
    return ort.OrtMemoryInfo(name, ort.OrtAllocatorType.ORT_DEVICE_ALLOCATOR, 0, ort.OrtMemType.DEFAULT)


class FakeBinding:
    def __init__(self, session):
        self.session = session
        self.inputs = {}
        self.targets = {}
        self.results = []
        self.events = []

    def bind_cpu_input(self, name, array):
        self.events.append(("cpu_input", name))
        self.inputs[name] = array

    def bind_ortvalue_input(self, name, value):
        self.events.append(("ortvalue_input", name, value.device))
        self.inputs[name] = value.array

    def bind_input(self, name, device_type, device_id, element_type, shape, buffer_ptr):
        assert device_id == 0
        self.events.append(("raw_input", name, device_type, tuple(shape), buffer_ptr))
        self.inputs[name] = FakeOrtValue.pointer_view(buffer_ptr, shape, element_type, device_type).array

    def bind_output(self, name, device_type="cpu", device_id=0, element_type=None, shape=None, buffer_ptr=None):
        assert device_id == 0
        self.events.append(("output", name, device_type, shape, buffer_ptr))
        self.targets[name] = (device_type, element_type, shape, buffer_ptr)

    def synchronize_inputs(self):
        self.events.append("sync_inputs")

    def synchronize_outputs(self):
        self.events.append("sync_outputs")

    def get_outputs(self):
        self.events.append("get_outputs")
        return self.results

    def copy_outputs_to_cpu(self):
        raise AssertionError("Bulk output readback would copy recurrent states")

    def clear_binding_inputs(self):
        self.events.append("clear_inputs")
        self.inputs.clear()

    def clear_binding_outputs(self):
        raise AssertionError("Clearing output bindings could invalidate live outputs")


class FakeSession:
    def __init__(self, inputs, outputs, compute=None):
        self.inputs, self.outputs = inputs, outputs
        self.input_info = [memory_info(x) for x in inputs]
        self.output_info = [memory_info(x) for x in outputs]
        self.compute = compute or (lambda _feed: {x.name: np.zeros(x.shape, x.dtype) for x in outputs})
        self.bindings = []
        self.error = None

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs

    def get_input_memory_infos(self):
        return self.input_info

    def get_output_memory_infos(self):
        return self.output_info

    def io_binding(self):
        binding = FakeBinding(self)
        self.bindings.append(binding)
        return binding

    def run_with_iobinding(self, binding):
        binding.events.append("run")
        if self.error:
            raise self.error
        arrays = self.compute(binding.inputs)
        for name, target in binding.targets.items():
            device, dtype, shape, pointer = target
            if pointer is None:
                value = FakeOrtValue(arrays[name].copy(), device)
            else:
                value = FakeOrtValue.pointer_view(pointer, shape, dtype, device)
                np.copyto(value.array, arrays[name])
            binding.results.append(value)


class FakeCudaMath:
    def __init__(self):
        self.noise = []

    def add(self, noise, slot):
        source = FakeOrtValue.pointer_view(noise.data_ptr(), noise.shape, np.float32, "cuda").array
        self.noise.append(source.copy())
        latent = FakeOrtValue.pointer_view(slot.data_ptr(), slot.shape, np.float32, "cuda").array
        np.add(source, latent, out=latent)


@pytest.fixture
def fake_cuda_io(monkeypatch):
    FakeOrtValue.allocations.clear()
    FakeOrtValue.metadata_calls.clear()
    fake_ort = SimpleNamespace(OrtValue=FakeOrtValue)
    monkeypatch.setattr(io, "ort", fake_ort)
    monkeypatch.setattr(engine, "ort", fake_ort)
    monkeypatch.setattr(io, "CudaMath", FakeCudaMath)


def test_input_values_follow_real_memory_placement_and_preserve_empty_shapes(fake_cuda_io):
    session = FakeSession(
        [node("cache", "cuda"), node("pos", "pinned", dtype=np.int64), node("empty", "cuda")],
        [node("text_embeddings", "cuda")],
    )
    bound = io.BoundSession(session, ("text_embeddings",))
    assert bound.input_devices == {"cache": "cuda", "pos": "cpu", "empty": "cuda"}
    assert bound.output_bindings == (("text_embeddings", "cuda"),)
    cache = bound.input_value("cache", np.arange(8, dtype=np.float32)[::2])
    pos = bound.input_value("pos", np.array([7], dtype=np.int64))
    empty = bound.input_value("empty", np.zeros((1, 16, 0, 64), dtype=np.float32))
    assert cache.device_name() == "cuda"
    np.testing.assert_array_equal(cache.array, [0, 2, 4, 6])
    assert pos.device_name() == "cpu"
    np.testing.assert_array_equal(pos.array, [7])
    assert empty.device_name() == "cuda"
    assert empty.shape() == [1, 16, 0, 64]
    assert empty.tensor_size_in_bytes() == 0


def test_bound_session_uses_exact_output_targets_and_no_bulk_readback(fake_cuda_io):
    session = FakeSession(
        [node("tokens", "cpu", dtype=np.int64), node("cache", "cuda"), node("sequence", "cuda")],
        [node("eos_logit", "cuda"), node("conditioning", "cuda")],
    )
    bound = io.BoundSession(session, ("conditioning", "eos_logit"))
    latents = io.CudaLatentBuffer(3, 32)
    _, sequence = latents.slot(0)
    feed = {"tokens": np.array([1], np.int64), "cache": FakeOrtValue(np.zeros(1, np.float32), "cuda"),
            "sequence": sequence}
    FakeOrtValue.metadata_calls.clear()
    values = bound.run(feed)
    assert [x.device for x in values] == ["cuda", "cpu"]
    assert not FakeOrtValue.metadata_calls
    assert session.bindings[0].events == [
        ("cpu_input", "tokens"),
        ("ortvalue_input", "cache", "cuda"),
        ("raw_input", "sequence", "cuda", (1, 1, 32), sequence.data_ptr()),
        ("output", "conditioning", "cuda", None, None),
        ("output", "eos_logit", "cpu", None, None),
        "sync_inputs", "run", "sync_outputs", "get_outputs", "clear_inputs",
    ]
    assert not session.bindings[0].inputs
    bound.run(feed)
    assert not FakeOrtValue.metadata_calls
    assert len(session.bindings) == 2


@pytest.mark.parametrize("metadata", ["input_info", "output_info"])
def test_incomplete_memory_placement_fails_startup(fake_cuda_io, metadata):
    session = FakeSession([node("token_ids", "cpu")], [node("text_embeddings", "cuda")])
    getattr(session, metadata).clear()
    with pytest.raises(ValueError, match="zip"):
        io.BoundSession(session, ("text_embeddings",))


def test_bound_session_releases_input_references_when_run_fails(fake_cuda_io):
    session = FakeSession([node("sequence", "cuda")], [node("conditioning", "cuda"), node("eos_logit", "cuda")])
    bound = io.BoundSession(session, ("conditioning", "eos_logit"))
    session.error = RuntimeError("CUDA failure")
    with pytest.raises(RuntimeError, match="CUDA failure"):
        bound.run({"sequence": FakeOrtValue(np.zeros((1, 1, 32), np.float32), "cuda")})
    assert session.bindings[0].events[-1] == "clear_inputs"
    assert not session.bindings[0].inputs


def test_flow_writes_into_bound_buffer_without_get_outputs(fake_cuda_io):
    session = FakeSession(
        [node("x", "cuda", shape=(1, 32))], [node("flow_dir", "cuda", shape=(1, 32))],
        compute=lambda feed: {"flow_dir": feed["x"]},
    )
    bound = io.BoundSession(session, ("flow_dir",))
    noise = FakeOrtValue(np.zeros((1, 32), np.float32), "cuda")
    buffer = io.CudaLatentBuffer(3, 32)
    another_buffer = io.CudaLatentBuffer(3, 32)
    for step, (target, index) in enumerate(((buffer, 0), (buffer, 1), (buffer, 2), (another_buffer, 0)), 1):
        noise.update_inplace(np.full((1, 32), step, np.float32))
        slot, _ = target.slot(index)
        FakeOrtValue.metadata_calls.clear()
        assert bound.run({"x": noise}, output_view=slot) is None
        assert not FakeOrtValue.metadata_calls
        binding = session.bindings[-1]
        assert binding.events == [
            ("ortvalue_input", "x", "cuda"), ("output", "flow_dir", "cuda", (1, 32), slot.data_ptr()),
            "sync_inputs", "run", "sync_outputs", "clear_inputs",
        ]
        assert not binding.inputs
        assert binding.get_outputs()[0].data_ptr() == slot.data_ptr()
        np.testing.assert_array_equal(target.allocation.owner.array[:, index, :], noise.array)


def test_raw_views_preserve_shape_offset_and_allocation_lifetime(fake_cuda_io):
    buffer = io.CudaLatentBuffer(3, 32)
    allocation = buffer.allocation
    assert buffer.capacity == 3
    for index in range(buffer.capacity):
        views = buffer.slot(index)
        slot, main_input = views
        decoder_input = buffer.decoder_input(index + 1)
        assert slot.allocation is main_input.allocation is decoder_input.allocation is allocation
        assert buffer.slot(index) is views
        assert slot.shape == (1, 32) and main_input.shape == (1, 1, 32)
        assert slot.data_ptr() == main_input.data_ptr() == allocation.pointer + index * 32 * 4
        assert decoder_input is buffer.decoder_input(index + 1)
        assert decoder_input.shape == (1, index + 1, 32)
        assert decoder_input.data_ptr() == allocation.pointer
    assert FakeOrtValue.metadata_calls == Counter(device_name=1, data_type=1, tensor_size_in_bytes=1, data_ptr=1)
    for index in (-1, 3):
        with pytest.raises(ValueError):
            buffer.slot(index)
    for count in (0, 4):
        with pytest.raises(ValueError):
            buffer.decoder_input(count)
    with pytest.raises(ValueError):
        buffer.slot(2)[0].reshape((1, 33))
    for offset in (-4, 1, 3 * 32 * 4):
        with pytest.raises(ValueError):
            io.CudaView(allocation, (1, 32), offset)
    with pytest.raises(ValueError):
        io.CudaAllocation(FakeOrtValue(np.zeros((1, 32), np.float32), "cpu"))
    with pytest.raises(ValueError):
        io.CudaAllocation(FakeOrtValue(np.zeros((1, 32), np.int64), "cuda"))


def test_cuda_math_calls_fp32_saxpy_synchronizes_and_checks_errors(monkeypatch):
    FakeOrtValue.allocations.clear()
    FakeOrtValue.metadata_calls.clear()
    cudart = SimpleNamespace(cudaSetDevice=Mock(return_value=0), cudaStreamSynchronize=Mock(return_value=0))

    def create_handle(out):
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p)).contents.value = 0xCAFE
        return 0

    seen = []
    alpha_refs = []

    def saxpy(handle, count, alpha, x, incx, y, incy):
        alpha_refs.append(alpha)
        value = ctypes.cast(alpha, ctypes.POINTER(ctypes.c_float)).contents.value
        seen.append((handle.value, count, value, x, incx, y, incy))
        src = FakeOrtValue.pointer_view(x, (count,), np.float32, "cuda").array
        dst = FakeOrtValue.pointer_view(y, (count,), np.float32, "cuda").array
        np.add(src, dst, out=dst)
        return 0

    cublas = SimpleNamespace(
        cublasCreate_v2=Mock(side_effect=create_handle),
        cublasDestroy_v2=Mock(return_value=0),
        cublasSaxpy_v2=Mock(side_effect=saxpy),
    )
    require_cuda = Mock(return_value=cudart)
    monkeypatch.setattr(io, "require_cuda", require_cuda)
    library = Mock(side_effect={"libcublas.so.13": cublas}.__getitem__)
    fake_ctypes = SimpleNamespace(
        CDLL=library, c_void_p=ctypes.c_void_p, c_int=ctypes.c_int, c_float=ctypes.c_float,
        POINTER=ctypes.POINTER, byref=ctypes.byref,
    )
    monkeypatch.setattr(io, "ctypes", fake_ctypes)

    owner = FakeOrtValue(np.arange(96, dtype=np.float32).reshape(1, 3, 32), "cuda")
    noise_value = FakeOrtValue(np.linspace(-1, 1, 32, dtype=np.float32).reshape(1, 32), "cuda")
    noise = io.CudaView(io.CudaAllocation(noise_value), (1, 32))
    slot = io.CudaView(io.CudaAllocation(owner), (1, 32), 32 * 4)
    expected = owner.array.copy()
    expected[:, 1, :] = noise_value.array + expected[:, 1, :]
    metadata_before = FakeOrtValue.metadata_calls.copy()

    math_api = io.CudaMath()
    try:
        require_cuda.assert_called_once_with()
        library.assert_called_once_with("libcublas.so.13")
        assert math_api._cudart is cudart
        math_api.add(noise, slot)
        assert seen == [(0xCAFE, 32, 1.0, noise.data_ptr(), 1, slot.data_ptr(), 1)]
        np.testing.assert_array_equal(owner.array, expected)
        cudart.cudaStreamSynchronize.assert_called_once()
        # Each operation selects the device in its current thread.
        assert [c.args for c in cudart.cudaSetDevice.call_args_list] == [(0,), (0,)]

        noise_value.update_inplace(np.full((1, 32), 0.25, np.float32))
        next_slot = io.CudaView(slot.allocation, (1, 32), 2 * 32 * 4)
        expected[:, 2, :] += noise_value.array
        math_api.add(noise, next_slot)
        np.testing.assert_array_equal(owner.array, expected)
        assert seen[-1] == (0xCAFE, 32, 1.0, noise.data_ptr(), 1, next_slot.data_ptr(), 1)
        assert alpha_refs[0] is alpha_refs[1]
        assert cudart.cudaStreamSynchronize.call_count == 2

        with pytest.raises(ValueError, match="matching CUDA FP32 vectors"):
            math_api.add(noise, io.CudaView(slot.allocation, (1, 16), slot.offset))
        assert cublas.cublasSaxpy_v2.call_count == 2

        cublas.cublasSaxpy_v2.side_effect = None
        cublas.cublasSaxpy_v2.return_value = 13
        with pytest.raises(RuntimeError, match="cublasSaxpy failed with status 13"):
            math_api.add(noise, slot)
        assert cudart.cudaStreamSynchronize.call_count == 2
        assert FakeOrtValue.metadata_calls == metadata_before
    finally:
        math_api.close()
        math_api.close()
    cublas.cublasDestroy_v2.assert_called_once()
    assert [c.args for c in cudart.cudaSetDevice.call_args_list] == [(0,)] * 5


DTYPES = {"float32": np.float32, "bool": np.bool_, "int64": np.int64}


def state_manifest(dtypes):
    return [
        {"input_name": f"state_{i}", "output_name": f"out_state_{i}", "dtype": dtype,
         "shape": [1, 0, 4] if dtype == "float32" else [1],
         "fill": "ones" if dtype == "bool" else "zeros"}
        for i, dtype in enumerate(dtypes)
    ]


def state_nodes(manifest, field):
    return [node(m[field], "cpu" if m["dtype"] == "int64" else "cuda", m["shape"], DTYPES[m["dtype"]])
            for m in manifest]


def fake_graphs(meta):
    main = meta["flow_lm_state_manifest"]
    decoder = meta["mimi_state_manifest"]
    ldim, dim = meta["latent_dim"], meta["conditioning_dim"]
    return (
        FakeSession([node("token_ids", "cuda", dtype=np.int64)], [node("text_embeddings", "cuda", (1, 3, dim))]),
        FakeSession(
            [node("sequence", "cuda"), node("text_embeddings", "cuda"), *state_nodes(main, "input_name")],
            [node("conditioning", "cuda", (1, dim)), node("eos_logit", "cuda"), *state_nodes(main, "output_name")],
        ),
        FakeSession([node(name, "cuda") for name in ("c", "s", "t", "x")], [node("flow_dir", "cuda", (1, ldim))]),
        FakeSession([node("latent", "cuda"), *state_nodes(decoder, "input_name")],
                    [node("audio", "cuda"), *state_nodes(decoder, "output_name")]),
    )


@pytest.fixture
def placement_meta():
    # State counts from the pinned Large v2 manifest.
    return {
        "latent_dim": 32,
        "conditioning_dim": 1024,
        "flow_lm_state_manifest": state_manifest(["float32", "float32", "int64"] * 24),
        "mimi_state_manifest": state_manifest(["float32"] * 16 + ["bool"] * 8 + ["int64"] * 2),
    }


def test_recurrent_state_targets_follow_the_next_input_device(fake_cuda_io, placement_meta):
    graphs = fake_graphs(placement_meta)
    for session in (graphs[1], graphs[3]):
        session.outputs.reverse()
        session.output_info.reverse()
    adapter = io.CudaIO(*graphs, placement_meta)
    main, decoder = placement_meta["flow_lm_state_manifest"], placement_meta["mimi_state_manifest"]
    assert adapter.text.output_bindings == (("text_embeddings", "cuda"),)
    assert adapter.flow.output_bindings == (("flow_dir", "cuda"),)
    assert tuple(device for _, device in adapter.main.output_bindings) == ("cuda", "cpu") + ("cuda", "cuda", "cpu") * 24
    assert tuple(device for _, device in adapter.decoder.output_bindings) == ("cpu",) + ("cuda",) * 24 + ("cpu",) * 2
    assert tuple(name for name, _ in adapter.main.output_bindings) == ("conditioning", "eos_logit", *(m["output_name"] for m in main))
    assert tuple(name for name, _ in adapter.decoder.output_bindings) == ("audio", *(m["output_name"] for m in decoder))
    assert adapter.main.state_names == tuple(m["input_name"] for m in main)
    assert adapter.decoder.state_names == tuple(m["input_name"] for m in decoder)


def test_main_runs_without_ortvalue_metadata_queries(fake_cuda_io, placement_meta):
    graphs = fake_graphs(placement_meta)
    adapter = io.CudaIO(*graphs, placement_meta)
    main = adapter.main
    host_feed = {arg.name: np.zeros(arg.shape, arg.dtype) for arg in graphs[1].inputs}
    values = main.run(host_feed)
    assert not FakeOrtValue.metadata_calls

    buffer = io.CudaLatentBuffer(3, placement_meta["latent_dim"])
    FakeOrtValue.metadata_calls.clear()
    for index in (0, 1, 2, 0):
        _, sequence = buffer.slot(index)
        feed = {"sequence": sequence, "text_embeddings": adapter.empty_text}
        feed.update(zip(main.state_names, values[2:]))
        values = main.run(feed)
    assert not FakeOrtValue.metadata_calls


@pytest.mark.parametrize("case, match", [
    ("changed_state_device", "changes device across ONNX runs"),
    ("changed_decoder_state_device", "changes device across ONNX runs"),
    ("cpu_float_state", "FP32 recurrent state"),
    ("cpu_conditioning", "floating-point intermediates must remain on CUDA"),
    ("cpu_text_output", "floating-point intermediates must remain on CUDA"),
    ("cpu_flow_output", "floating-point intermediates must remain on CUDA"),
    ("cpu_flow_input", "floating-point intermediates must remain on CUDA"),
    ("cpu_sequence_input", "floating-point intermediates must remain on CUDA"),
    ("cpu_decoder_input", "floating-point intermediates must remain on CUDA"),
    ("changed_text_output", "do not match the pinned bundle manifest"),
    ("changed_flow_output", "do not match the pinned bundle manifest"),
    ("changed_manifest", "do not match the pinned bundle manifest"),
])
def test_bad_state_or_intermediate_placement_fails_startup(fake_cuda_io, placement_meta, case, match):
    graphs = fake_graphs(placement_meta)
    main = graphs[1]
    if case == "changed_state_device":
        main.output_info[2] = memory_info(node("state", "cpu"))
    elif case == "changed_decoder_state_device":
        graphs[3].output_info[17] = memory_info(node("state", "cpu"))  # bool state
    elif case == "cpu_float_state":
        main.input_info[2] = main.output_info[2] = memory_info(node("state", "cpu"))
    elif case == "cpu_conditioning":
        main.output_info[0] = memory_info(node("conditioning", "cpu"))
    elif case == "cpu_text_output":
        graphs[0].output_info[0] = memory_info(node("text_embeddings", "cpu"))
    elif case == "cpu_flow_output":
        graphs[2].output_info[0] = memory_info(node("flow_dir", "cpu"))
    elif case == "cpu_flow_input":
        graphs[2].input_info[0] = memory_info(node("c", "cpu"))
    elif case == "cpu_sequence_input":
        main.input_info[0] = memory_info(node("sequence", "cpu"))
    elif case == "cpu_decoder_input":
        graphs[3].input_info[0] = memory_info(node("latent", "cpu"))
    elif case == "changed_text_output":
        graphs[0].outputs[0].name = "unexpected_embeddings"
    elif case == "changed_flow_output":
        graphs[2].outputs[0].name = "unexpected_flow"
    else:
        main.outputs[2].name = "unexpected_state"
    with pytest.raises(RuntimeError, match=match):
        io.CudaIO(*graphs, placement_meta)


@pytest.mark.parametrize("text, eos_start, temperature, frames_per_chunk, repeat", [
    ("one two three four five", 5, 0.53, [1, 3, 3, 1], True),
    ("Salom", 4, 0.0, [1, 3, 3, 2], False),
    ("Salom", 0, 0.53, [1, 3, 3], False),
], ids=["long", "short-zero-temperature", "early-eos"])
def test_stream_retains_original_rng_eos_and_decoder_chunks(
    fake_cuda_io, tmp_path, text, eos_start, temperature, frames_per_chunk, repeat,
):
    ldim, dim = 32, 8
    meta = {
        "latent_dim": ldim, "conditioning_dim": dim, "temperature": 0.3,
        "tokens_per_second_estimate": 1.5, "gen_seconds_padding": 2.0, "frame_rate": 12.5,
        "eos_threshold": -4.0, "min_frames_before_eos": 2, "fade_in_samples": 3,
        "flow_lm_state_manifest": state_manifest(["float32", "int64"]),
        "mimi_state_manifest": state_manifest(["float32", "bool", "int64"]),
    }
    text_session, main, flow, decoder = fake_graphs(meta)
    consumed_sequences, decoder_chunks = [], []
    noise_inputs = []
    main_states = tuple((m["input_name"], m["output_name"]) for m in meta["flow_lm_state_manifest"])
    decoder_states = tuple((m["input_name"], m["output_name"]) for m in meta["mimi_state_manifest"])

    def unchanged_states(feed, names):
        return {output_name: feed[input_name].copy() for input_name, output_name in names}

    def main_compute(feed):
        # Prefill has no current latent.
        seq = feed["sequence"]
        if seq.shape[1]:
            if not consumed_sequences:
                assert seq is bos.array
            assert feed["text_embeddings"] is empty.array
            consumed_sequences.append(seq.copy())
        eos = 0.0 if seq.shape[1] and len(consumed_sequences) - 1 >= eos_start else -10.0
        return {
            "conditioning": np.zeros((1, dim), np.float32),
            "eos_logit": np.array([eos], np.float32),
            **unchanged_states(feed, main_states),
        }

    def flow_compute(feed):
        assert feed["s"] is s0.array and feed["t"] is s1.array
        noise_inputs.append(feed["x"])
        return {"flow_dir": np.full_like(feed["x"], 0.125)}

    def decoder_compute(feed):
        latent = feed["latent"].copy()
        decoder_chunks.append(latent)
        return {"audio": latent.reshape(-1).copy(), **unchanged_states(feed, decoder_states)}

    main.compute = main_compute
    flow.compute = flow_compute
    decoder.compute = decoder_compute

    (tmp_path / "voices").mkdir()
    np.save(tmp_path / "voices" / "f1.npy", np.zeros((1, 3, dim), np.float32))
    tts = engine.PocketONNX.__new__(engine.PocketONNX)
    tts.dir, tts.meta, tts.ldim, tts.dim = tmp_path, meta, ldim, dim
    tts.normalize = None
    tts.voices = {}
    tts.tok = SimpleNamespace(encode=lambda _text: SimpleNamespace(ids=[1, 2, 3]))
    tts.text_cond, tts.main, tts.flow, tts.dec = text_session, main, flow, decoder
    tts._io = io.CudaIO(text_session, main, flow, decoder, meta)
    bos, empty, s0, s1 = tts._io.bos_sequence, tts._io.empty_text, tts._io.s0, tts._io.s1
    assert [value.device for value in (bos, empty, s0, s1)] == ["cuda"] * 4
    assert all(value.array.dtype == np.float32 for value in (bos, empty, s0, s1))
    assert bos.array.shape == (1, 1, ldim) and np.isnan(bos.array).all()
    assert empty.array.shape == (1, 0, dim)
    np.testing.assert_array_equal(s0.array, np.zeros((1, 1), np.float32))
    np.testing.assert_array_equal(s1.array, np.ones((1, 1), np.float32))

    class StateWithoutInputNameReads(dict):
        def __getitem__(self, key):
            assert key != "input_name", "State input names must be cached at initialization"
            return super().__getitem__(key)

    for name in ("flow_lm_state_manifest", "mimi_state_manifest"):
        meta[name] = [StateWithoutInputNameReads(state) for state in meta[name]]

    def generate():
        return list(tts.stream(text, "", "f1", seed=17, temperature=temperature, prepared=True))

    audio_chunks = generate()

    # At eos_step + after, Main runs once more without sampling.
    frames = sum(frames_per_chunk)
    rng = np.random.default_rng(17)
    expected_noise = [(rng.standard_normal((1, ldim)) * float(np.sqrt(temperature))).astype(np.float32)
                      for _ in range(frames)]
    expected_latents = [noise + np.float32(0.125) for noise in expected_noise]
    np.testing.assert_array_equal(np.stack(tts._io.math.noise), np.stack(expected_noise))
    assert len(consumed_sequences) == frames + 1
    assert np.isnan(consumed_sequences[0]).all()  # Original BOS marker.
    for seq, previous in zip(consumed_sequences[1:], expected_latents):
        np.testing.assert_array_equal(seq, previous[:, None, :])

    assert [chunk.shape[1] for chunk in decoder_chunks] == frames_per_chunk
    np.testing.assert_array_equal(np.concatenate(decoder_chunks, axis=1).reshape(frames, ldim),
                                  np.concatenate(expected_latents, axis=0))
    expected_audio = np.concatenate(expected_latents, axis=0).reshape(-1)
    expected_audio[:3] *= np.linspace(0, 1, 3, dtype=np.float32)
    np.testing.assert_array_equal(np.concatenate(audio_chunks), expected_audio)
    assert [value.device_name() for value in tts.voices["f1"]] == ["cuda", "cpu"]

    # Reuse constants, not per-fragment buffers.
    first_noise = noise_inputs[0]
    assert all(value is first_noise for value in noise_inputs)
    if repeat:
        first_latent_ptr = flow.bindings[0].targets["flow_dir"][3]
        consumed_sequences.clear()
        decoder_chunks.clear()
        noise_inputs.clear()
        tts._io.math.noise.clear()
        repeated_chunks = generate()
        assert noise_inputs[0] is not first_noise
        assert flow.bindings[frames].targets["flow_dir"][3] != first_latent_ptr
        assert [chunk.shape for chunk in repeated_chunks] == [chunk.shape for chunk in audio_chunks]
        np.testing.assert_array_equal(np.concatenate(repeated_chunks), expected_audio)
        np.testing.assert_array_equal(np.stack(tts._io.math.noise), np.stack(expected_noise))
    assert all("get_outputs" not in binding.events for binding in flow.bindings)
    assert np.isnan(bos.array).all()
    np.testing.assert_array_equal(s0.array, np.zeros((1, 1), np.float32))
    np.testing.assert_array_equal(s1.array, np.ones((1, 1), np.float32))
