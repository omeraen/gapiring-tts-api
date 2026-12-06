from __future__ import annotations

import ctypes
import gc
import itertools
import math
import weakref
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import onnxruntime as ort
import pytest
from gapiring import _cuda_io as io, engine
from onnxruntime.capi import onnxruntime_pybind11_state as native


class FakeOrtValue:
    pointers = itertools.count(0x10000, 0x10000)
    allocations = weakref.WeakValueDictionary()
    metadata_calls = Counter()

    def __init__(self, array, device=None, pointer=None):
        if isinstance(array, FakeOrtValue):
            # A Python OrtValue wrapper must retain its native tensor.
            self._native = array
            self.array, self.device, self.pointer = array.array, array.device, array.pointer
            return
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

    def _get_c_value(self):
        return getattr(self, "_native", self)

    def numpy(self):
        assert self.device == "cpu", "Unnecessary GPU -> CPU tensor readback"
        return self.array


class FakeOrtValueVector:
    def __init__(self):
        self.values = []
        self.events = []

    def reserve(self, count):
        self.events.append(("reserve", count))

    def push_back(self, value):
        self.events.append(("ortvalue", value.device, value.pointer))
        self.values.append(value)

    def push_back_batch(self, owners, pointers, dtypes, shapes, devices):
        for owner, pointer, dtype, shape, device in zip(owners, pointers, dtypes, shapes, devices, strict=True):
            assert device.device_type() == 1 and device.device_id() == 0
            assert owner.device == "cuda"
            assert owner.pointer <= pointer < owner.pointer + owner.array.nbytes
            self.events.append(("raw", "cuda", tuple(shape), pointer))
            self.values.append(FakeOrtValue.pointer_view(pointer, shape, dtype, "cuda"))

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return self.values[index]


def node(name, device, shape=(1,), dtype=np.float32):
    return SimpleNamespace(name=name, device=device, shape=shape, dtype=dtype)


def memory_info(node_arg):
    name = {"cpu": "Cpu", "cuda": "Cuda", "pinned": "CudaPinned"}[node_arg.device]
    return ort.OrtMemoryInfo(name, ort.OrtAllocatorType.ORT_DEVICE_ALLOCATOR, 0, ort.OrtMemType.DEFAULT)


def device_names(devices):
    names = {native.OrtDevice.cpu(): "cpu", native.OrtDevice.cuda(): "cuda"}
    assert all(device.device_id() == 0 for device in devices)
    return tuple(names[device.device_type()] for device in devices)


class FakeBinding:
    def __init__(self):
        self.inputs = {}
        self.target = None
        self.events = []

    def bind_ortvalue_input(self, name, value):
        self.events.append(("ortvalue_input", name, value.device))
        self.inputs[name] = value.array

    def bind_output(self, name, device_type, device_id, element_type, shape, buffer_ptr):
        assert device_type == "cuda" and device_id == 0
        assert element_type == np.float32 and buffer_ptr is not None
        assert self.target is None
        self.events.append(("output", name, device_type, shape, buffer_ptr))
        self.target = SimpleNamespace(name=name, shape=shape, pointer=buffer_ptr)

    def synchronize_inputs(self):
        self.events.append("sync_inputs")

    def synchronize_outputs(self):
        self.events.append("sync_outputs")

    def get_outputs(self):
        raise AssertionError("Flow must write to its bound buffer without reading outputs")

    def copy_outputs_to_cpu(self):
        raise AssertionError("Flow must not copy its output to CPU")

    def clear_binding_inputs(self):
        self.events.append("clear_inputs")
        self.inputs.clear()


class FakeSession:
    def __init__(self, inputs, outputs, compute=None):
        self.inputs, self.outputs = inputs, outputs
        self.input_info = [memory_info(x) for x in inputs]
        self.output_info = [memory_info(x) for x in outputs]
        self.compute = compute or (lambda _feed: {x.name: np.zeros(x.shape, x.dtype) for x in outputs})
        self.bindings = []
        self.vector_calls = []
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
        binding = FakeBinding()
        self.bindings.append(binding)
        return binding

    def run_with_iobinding(self, binding):
        binding.events.append("run")
        if self.error:
            raise self.error
        target = binding.target
        value = FakeOrtValue.pointer_view(target.pointer, target.shape, np.float32, "cuda")
        np.copyto(value.array, self.compute(binding.inputs)[target.name])

    def run_with_ortvaluevector(self, options, input_names, inputs, output_names, outputs, devices):
        assert not outputs.values, "Do not reuse live output tensors"
        assert set(input_names) == {x.name for x in self.inputs}
        assert set(output_names) == {x.name for x in self.outputs}
        feed = dict(zip(input_names, (v.array for v in inputs.values), strict=True))
        targets = device_names(devices)
        self.vector_calls.append(SimpleNamespace(
            input_names=tuple(input_names), events=inputs.events.copy(),
            output_names=tuple(output_names), targets=targets,
            inputs_ref=weakref.ref(inputs),
            input_refs=[weakref.ref(v) for v in inputs.values],
            input_shapes=[a.shape for a in feed.values()],
        ))
        if self.error:
            raise self.error
        arrays = self.compute(feed)
        outputs.values.extend(FakeOrtValue(arrays[name].copy(), device)
                              for name, device in zip(output_names, targets, strict=True))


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
    fake_ort = SimpleNamespace(OrtValue=FakeOrtValue, OrtDevice=ort.OrtDevice, RunOptions=ort.RunOptions)
    monkeypatch.setattr(io, "ort", fake_ort)
    monkeypatch.setattr(engine, "ort", fake_ort)
    monkeypatch.setattr(io, "CudaMath", FakeCudaMath)
    monkeypatch.setattr(io, "OrtValueVector", FakeOrtValueVector)


def test_input_values_follow_real_memory_placement_and_preserve_empty_shapes(fake_cuda_io):
    session = FakeSession(
        [node("cache", "cuda"), node("pos", "pinned", dtype=np.int64), node("empty", "cuda")],
        [node("text_embeddings", "cuda")],
    )
    bound = io.BoundSession(session, ("text_embeddings",))
    assert bound.input_devices == {"cache": "cuda", "pos": "cpu", "empty": "cuda"}
    assert bound._output_names == ("text_embeddings",)
    assert device_names(bound._output_devices) == ("cuda",)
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
    with pytest.raises(RuntimeError, match="does not have configuration"):
        bound._run_options.get_run_config_entry("disable_synchronize_execution_providers")
    latents = io.CudaLatentBuffer(3, 32)
    _, sequence = latents.slot(0)
    feed = {"tokens": np.array([1], np.int64), "cache": FakeOrtValue(np.zeros(1, np.float32), "cuda"),
            "sequence": sequence}
    FakeOrtValue.metadata_calls.clear()
    values = bound.run(feed)
    assert [x.device for x in values] == ["cuda", "cpu"]
    assert not FakeOrtValue.metadata_calls
    assert not session.bindings
    call = session.vector_calls[0]
    assert call.input_names == tuple(feed)
    assert call.output_names == ("conditioning", "eos_logit")
    assert call.targets == ("cuda", "cpu")
    assert call.events[0] == ("reserve", 3)
    assert call.events[1][:2] == ("ortvalue", "cpu")
    assert call.events[2] == ("ortvalue", "cuda", feed["cache"].pointer)
    assert call.events[3] == ("raw", "cuda", (1, 1, 32), sequence.data_ptr())
    assert call.inputs_ref() is None


def test_bound_session_releases_input_references_when_run_fails(fake_cuda_io):
    session = FakeSession([node("sequence", "cuda")], [node("conditioning", "cuda"), node("eos_logit", "cuda")])
    bound = io.BoundSession(session, ("conditioning", "eos_logit"))
    session.error = RuntimeError("CUDA failure")
    with pytest.raises(RuntimeError, match="CUDA failure"):
        bound.run({"sequence": FakeOrtValue(np.zeros((1, 1, 32), np.float32), "cuda")})
    session.error = None
    gc.collect()
    assert session.vector_calls[0].inputs_ref() is None
    assert all(ref() is None for ref in session.vector_calls[0].input_refs)
    # A failed call leaves no cached input/output vector behind.
    assert len(bound.run({"sequence": FakeOrtValue(np.ones((1, 1, 32), np.float32), "cuda")})) == 2


def test_flow_releases_input_references_when_run_fails(fake_cuda_io):
    session = FakeSession([node("x", "cuda")], [node("flow_dir", "cuda", (1, 32))])
    bound = io.BoundSession(session, ("flow_dir",))
    slot, _ = io.CudaLatentBuffer(1, 32).slot(0)
    session.error = RuntimeError("CUDA failure")
    feed = {"x": FakeOrtValue(np.zeros((1, 32), np.float32), "cuda")}
    with pytest.raises(RuntimeError, match="CUDA failure"):
        bound.run_into_view(feed, output_view=slot)
    assert session.bindings[0].events[-1] == "clear_inputs"
    assert not session.bindings[0].inputs
    session.error = None
    assert bound.run_into_view(feed, output_view=slot) is None
    assert not session.vector_calls


def test_vector_uses_fresh_dynamic_outputs_and_keeps_live_values(fake_cuda_io):
    manifest = [
        {"input_name": "cache", "output_name": "new_cache", "dtype": "float32"},
        {"input_name": "pos", "output_name": "new_pos", "dtype": "int64"},
    ]

    def compute(feed):
        return {
            "new_cache": np.concatenate((feed["cache"], feed["sequence"]), axis=1),
            "new_pos": feed["pos"] + np.int64(1),
            "eos_logit": np.array([-1], np.float32),
            "conditioning": np.array([7], np.float32),
        }

    session = FakeSession(
        [node("sequence", "cuda"), node("cache", "cuda"), node("pos", "cpu", dtype=np.int64)],
        [node("new_pos", "cpu", dtype=np.int64), node("new_cache", "cuda"),
         node("eos_logit", "cuda"), node("conditioning", "cuda")],
        compute,
    )
    bound = io.BoundSession(session, ("conditioning", "eos_logit"), manifest=manifest)
    buffer = io.CudaLatentBuffer(3, 4)
    buffer.allocation.owner.array[:] = np.arange(12, dtype=np.float32).reshape(1, 3, 4)
    # Empty cache and scalar CPU position are initial NumPy inputs.
    _, seq = buffer.slot(0)
    old = bound.run({"sequence": seq, "cache": np.zeros((1, 0, 4), np.float32),
                     "pos": np.array(0, np.int64)})
    call = session.vector_calls[-1]
    assert call.input_shapes == [(1, 1, 4), (1, 0, 4), ()]
    assert call.output_names == ("conditioning", "eos_logit", "new_cache", "new_pos")
    assert call.targets == ("cuda", "cpu", "cuda", "cpu")
    assert all(ref() is None for ref in call.input_refs)
    np.testing.assert_array_equal(old[2].array, [[[0, 1, 2, 3]]])

    _, seq = buffer.slot(1)
    new = bound.run({"sequence": seq, "cache": old[2], "pos": old[3]})
    assert new[2].shape() == [1, 2, 4]
    assert new[2].pointer != old[2].pointer
    np.testing.assert_array_equal(old[2].array, [[[0, 1, 2, 3]]])
    np.testing.assert_array_equal(new[2].array, [[[0, 1, 2, 3], [4, 5, 6, 7]]])
    np.testing.assert_array_equal(new[3].numpy(), 2)
    old_input_refs = session.vector_calls[-1].input_refs
    del old
    gc.collect()
    assert all(ref() is None for ref in old_input_refs)
    assert not session.bindings


def test_numpy_inputs_are_owned_and_preserve_noncontiguous_data(fake_cuda_io):
    array = np.arange(8, dtype=np.float32)[::2]
    scalar = np.array(5, np.int64)

    def compute(feed):
        assert not np.shares_memory(feed["array"], array)
        assert not np.shares_memory(feed["scalar"], scalar)
        assert feed["scalar"].shape == ()
        return {"audio": feed["array"] + feed["scalar"]}

    session = FakeSession([node("array", "cpu"), node("scalar", "cpu", dtype=np.int64)],
                          [node("audio", "cpu")], compute)
    bound = io.BoundSession(session, ("audio",))
    result = bound.run({"array": array, "scalar": scalar})[0]
    np.testing.assert_array_equal(result.numpy(), [5, 7, 9, 11])


def test_native_vector_keeps_returned_ortvalues_alive():
    # Exercise the actual pybind11 lifetime contract without needing a GPU.
    value = ort.OrtValue.ortvalue_from_shape_and_type((1, 2), np.float32)
    value.update_inplace(np.array([[3, 4]], np.float32))
    vector = io.OrtValueVector()
    vector.push_back(value._get_c_value())
    retained = ort.OrtValue(vector[0])
    del value, vector
    gc.collect()
    np.testing.assert_array_equal(retained.numpy(), [[3, 4]])


def test_flow_writes_into_bound_buffer_without_get_outputs(fake_cuda_io):
    session = FakeSession(
        [node(name, "cuda") for name in ("c", "s", "t", "x")],
        [node("flow_dir", "cuda", shape=(1, 32))],
        compute=lambda feed: {"flow_dir": feed["x"]},
    )
    bound = io.BoundSession(session, ("flow_dir",))
    noise = FakeOrtValue(np.zeros((1, 32), np.float32), "cuda")
    feed = {"c": FakeOrtValue(np.zeros((1, 1024), np.float32), "cuda"),
            "s": FakeOrtValue(np.zeros((1, 1), np.float32), "cuda"),
            "t": FakeOrtValue(np.ones((1, 1), np.float32), "cuda"), "x": noise}
    buffer = io.CudaLatentBuffer(3, 32)
    another_buffer = io.CudaLatentBuffer(3, 32)
    for step, (target, index) in enumerate(((buffer, 0), (buffer, 1), (buffer, 2), (another_buffer, 0)), 1):
        noise.update_inplace(np.full((1, 32), step, np.float32))
        slot, _ = target.slot(index)
        FakeOrtValue.metadata_calls.clear()
        assert bound.run_into_view(feed, output_view=slot) is None
        assert not FakeOrtValue.metadata_calls
        binding = session.bindings[-1]
        assert binding.events == [
            *(("ortvalue_input", name, "cuda") for name in ("c", "s", "t", "x")),
            ("output", "flow_dir", "cuda", (1, 32), slot.data_ptr()),
            "run", "clear_inputs",
        ]
        assert not binding.inputs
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


def test_raw_view_retains_its_owner_until_view_is_released(fake_cuda_io):
    buffer = io.CudaLatentBuffer(3, 32)
    view = buffer.slot(2)[1]
    owner = weakref.ref(buffer.allocation.owner)
    pointer = owner().pointer
    del buffer
    gc.collect()
    assert owner() is not None
    assert view.data_ptr() == pointer + 2 * 32 * 4
    del view
    gc.collect()
    assert owner() is None


def test_cuda_math_calls_fp32_saxpy_synchronizes_and_checks_errors(monkeypatch):
    FakeOrtValue.allocations.clear()
    FakeOrtValue.metadata_calls.clear()
    cudart = SimpleNamespace(cudaSetDevice=Mock(return_value=0), cudaStreamSynchronize=Mock(return_value=0))

    def create_handle(out):
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p)).contents.value = 0xCAFE
        return 0

    seen = []

    def saxpy(handle, count, alpha, x, incx, y, incy):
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
        cudart.cudaStreamSynchronize.assert_called_once_with(None)
        # Each operation selects the device in its current thread.
        assert [c.args for c in cudart.cudaSetDevice.call_args_list] == [(0,), (0,)]

        noise_value.update_inplace(np.full((1, 32), 0.25, np.float32))
        next_slot = io.CudaView(slot.allocation, (1, 32), 2 * 32 * 4)
        expected[:, 2, :] += noise_value.array
        math_api.add(noise, next_slot)
        np.testing.assert_array_equal(owner.array, expected)
        assert seen[-1] == (0xCAFE, 32, 1.0, noise.data_ptr(), 1, next_slot.data_ptr(), 1)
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
    assert adapter.text._output_names == ("text_embeddings",)
    assert device_names(adapter.text._output_devices) == ("cuda",)
    assert adapter.flow._output_names == ("flow_dir",)
    assert device_names(adapter.flow._output_devices) == ("cuda",)
    assert device_names(adapter.main._output_devices) == ("cuda", "cpu") + ("cuda", "cuda", "cpu") * 24
    assert device_names(adapter.decoder._output_devices) == ("cpu",) + ("cuda",) * 24 + ("cpu",) * 2
    assert adapter.main._output_names == ("conditioning", "eos_logit", *(m["output_name"] for m in main))
    assert adapter.decoder._output_names == ("audio", *(m["output_name"] for m in decoder))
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
    ("cpu_float_state", "FP32 recurrent state"),
    ("cpu_flow_output", "floating-point intermediates must remain on CUDA"),
    ("cpu_sequence_input", "floating-point intermediates must remain on CUDA"),
    ("extra_flow_output", "do not match the pinned bundle manifest"),
    ("changed_manifest", "do not match the pinned bundle manifest"),
])
def test_bad_state_or_intermediate_placement_fails_startup(fake_cuda_io, placement_meta, case, match):
    graphs = fake_graphs(placement_meta)
    main = graphs[1]
    if case == "changed_state_device":
        main.output_info[2] = memory_info(node("state", "cpu"))
    elif case == "cpu_float_state":
        main.input_info[2] = main.output_info[2] = memory_info(node("state", "cpu"))
    elif case == "cpu_flow_output":
        graphs[2].output_info[0] = memory_info(node("flow_dir", "cpu"))
    elif case == "cpu_sequence_input":
        main.input_info[0] = memory_info(node("sequence", "cpu"))
    elif case == "extra_flow_output":
        extra = node("unexpected_flow", "cuda")
        graphs[2].outputs.append(extra)
        graphs[2].output_info.append(memory_info(extra))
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
        first_latent_ptr = flow.bindings[0].target.pointer
        consumed_sequences.clear()
        decoder_chunks.clear()
        noise_inputs.clear()
        tts._io.math.noise.clear()
        repeated_chunks = generate()
        assert noise_inputs[0] is not first_noise
        assert flow.bindings[frames].target.pointer != first_latent_ptr
        assert [chunk.shape for chunk in repeated_chunks] == [chunk.shape for chunk in audio_chunks]
        np.testing.assert_array_equal(np.concatenate(repeated_chunks), expected_audio)
        np.testing.assert_array_equal(np.stack(tts._io.math.noise), np.stack(expected_noise))
    assert np.isnan(bos.array).all()
    np.testing.assert_array_equal(s0.array, np.zeros((1, 1), np.float32))
    np.testing.assert_array_equal(s1.array, np.ones((1, 1), np.float32))
