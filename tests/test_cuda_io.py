from __future__ import annotations

import gc
import itertools
import math
import weakref
from collections import Counter
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import pytest
from gapi_tts import _cuda_io as io
from onnxruntime.capi import onnxruntime_pybind11_state as native


class FakeOrtValue:
    pointers = itertools.count(0x10000, 0x10000)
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

    @classmethod
    def ortvalue_from_numpy(cls, array, device_type="cpu", device_id=0):
        assert device_id == 0
        assert array.flags.c_contiguous
        return cls(array.copy(), device_type)

    @classmethod
    def ortvalue_from_shape_and_type(cls, shape, element_type, device_type="cpu", device_id=0):
        assert device_id == 0
        return cls(np.zeros(shape, dtype=element_type), device_type)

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
            offset = pointer - owner.pointer
            size = math.prod(shape) * np.dtype(dtype).itemsize
            assert 0 <= offset < owner.array.nbytes and offset + size <= owner.array.nbytes
            array = np.ndarray(shape, dtype=dtype, buffer=owner.array, offset=offset)
            self.events.append(("raw", "cuda", tuple(shape), pointer))
            self.values.append(FakeOrtValue(array, "cuda", pointer))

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


class FakeSession:
    def __init__(self, inputs, outputs, compute=None):
        self.inputs, self.outputs = inputs, outputs
        self.input_info = [memory_info(x) for x in inputs]
        self.output_info = [memory_info(x) for x in outputs]
        self.compute = compute or (lambda _feed: {x.name: np.zeros(x.shape, x.dtype) for x in outputs})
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

    def run_with_ortvaluevector(self, options, input_names, inputs, output_names, outputs, devices):
        assert not outputs.values, "Do not reuse live output tensors"
        assert set(input_names) == {x.name for x in self.inputs}
        assert set(output_names) == {x.name for x in self.outputs}
        feed = dict(zip(input_names, (v.array for v in inputs.values), strict=True))
        targets = device_names(devices)
        self.vector_calls.append(SimpleNamespace(
            input_names=input_names, events=inputs.events.copy(),
            output_names=output_names, targets=targets,
            inputs_ref=weakref.ref(inputs), outputs_ref=weakref.ref(outputs),
            input_refs=[weakref.ref(v) for v in inputs.values],
            input_shapes=[a.shape for a in feed.values()],
        ))
        if self.error:
            raise self.error
        arrays = self.compute(feed)
        outputs.values.extend(FakeOrtValue(arrays[name].copy(), device)
                              for name, device in zip(output_names, targets, strict=True))


@pytest.fixture
def fake_cuda_io(monkeypatch):
    FakeOrtValue.metadata_calls.clear()
    fake_ort = SimpleNamespace(OrtValue=FakeOrtValue, OrtDevice=ort.OrtDevice, RunOptions=ort.RunOptions)
    monkeypatch.setattr(io, "ort", fake_ort)
    monkeypatch.setattr(io, "OrtValueVector", FakeOrtValueVector)


def test_text_embedding_outputs_remain_on_cuda(fake_cuda_io):
    session = FakeSession([node("token_ids", "cuda", dtype=np.int64)],
                          [node("text_embeddings", "cuda", (1, 3, 32))])
    bound = io.BoundSession(session, "token_ids", "text_embeddings")
    assert bound.input_devices == {"token_ids": "cuda"}
    assert bound._input_names == ("token_ids",)
    assert bound._output_names == ("text_embeddings",)
    assert device_names(bound._output_devices) == ("cuda",)
    result, = bound.run(np.array([[1, 2, 3]], np.int64))
    assert result.device_name() == "cuda" and result.shape() == [1, 3, 32]


MANIFEST = (
    {"input_name": "cache", "output_name": "new_cache", "dtype": "float32"},
    {"input_name": "pos", "output_name": "new_pos", "dtype": "int64"},
)


def decoder_session():
    def compute(feed):
        updated = np.concatenate((feed["cache"], feed["latent"]), axis=1)
        return {"new_cache": updated, "new_pos": feed["pos"] + np.int64(feed["latent"].shape[1]),
                "audio": feed["latent"].reshape(-1).copy()}

    return FakeSession(
        [node("latent", "cuda"), node("cache", "cuda"), node("pos", "pinned", dtype=np.int64)],
        [node("new_pos", "pinned", dtype=np.int64), node("new_cache", "cuda"), node("audio", "cuda")],
        compute,
    )


def test_bound_mimi_session_uses_exact_output_targets_and_no_bulk_readback(fake_cuda_io):
    session = decoder_session()
    bound = io.BoundSession(session, "latent", "audio", manifest=MANIFEST)
    assert bound.input_devices == {"latent": "cuda", "cache": "cuda", "pos": "cpu"}
    with pytest.raises(RuntimeError, match="does not have configuration"):
        bound._run_options.get_run_config_entry("disable_synchronize_execution_providers")
    latents = io.CudaLatentBuffer(3, 32)
    view = latents.decoder_input(1)
    cache = FakeOrtValue(np.zeros((1, 2, 32), np.float32), "cuda")
    FakeOrtValue.metadata_calls.clear()
    bound.run(view, (cache, np.array([1], np.int64)))
    assert not FakeOrtValue.metadata_calls
    call = session.vector_calls[0]
    assert call.input_names == ("latent", "cache", "pos")
    assert call.output_names == ("audio", "new_cache", "new_pos")
    assert call.targets == ("cpu", "cuda", "cpu")
    assert call.events[0] == ("reserve", 3)
    assert call.events[1] == ("raw", "cuda", (1, 1, 32), view.data_ptr())
    assert call.events[2] == ("ortvalue", "cuda", cache.pointer)
    assert call.events[3][:2] == ("ortvalue", "cpu")
    assert call.inputs_ref() is None and call.outputs_ref() is None


@pytest.mark.parametrize("state_count", [1, 3])
def test_bound_session_rejects_wrong_state_count(fake_cuda_io, state_count):
    session = decoder_session()
    bound = io.BoundSession(session, "latent", "audio", manifest=MANIFEST)
    with pytest.raises(ValueError, match="Recurrent state count"):
        bound.run(np.zeros(1, np.float32), [np.zeros(1, np.int64)] * state_count)
    assert not session.vector_calls


def test_bound_session_releases_input_references_when_run_fails(fake_cuda_io):
    session = FakeSession([node("latent", "cuda")], [node("audio", "cuda")])
    bound = io.BoundSession(session, "latent", "audio")
    session.error = RuntimeError("CUDA failure")
    with pytest.raises(RuntimeError, match="CUDA failure"):
        bound.run(FakeOrtValue(np.zeros((1, 1, 32), np.float32), "cuda"))
    session.error = None
    gc.collect()
    assert session.vector_calls[0].inputs_ref() is None and session.vector_calls[0].outputs_ref() is None
    assert all(item() is None for item in session.vector_calls[0].input_refs)
    assert len(bound.run(FakeOrtValue(np.ones((1, 1, 32), np.float32), "cuda"))) == 1


def test_vector_uses_fresh_dynamic_outputs_and_keeps_live_values(fake_cuda_io):
    session = decoder_session()
    bound = io.BoundSession(session, "latent", "audio", manifest=MANIFEST)
    buffer = io.CudaLatentBuffer(3, 4)
    buffer.allocation.owner.array[:] = np.arange(12, dtype=np.float32).reshape(1, 3, 4)

    old = bound.run(buffer.decoder_input(1), (np.zeros((1, 0, 4), np.float32), np.array(0, np.int64)))
    call = session.vector_calls[-1]
    assert call.input_shapes == [(1, 1, 4), (1, 0, 4), ()]
    assert all(item() is None for item in call.input_refs)
    np.testing.assert_array_equal(old[1].array, [[[0, 1, 2, 3]]])

    buffer.allocation.owner.array[:, 0, :] = np.arange(4, 8, dtype=np.float32)
    new = bound.run(buffer.decoder_input(2), old[1:])
    assert call.outputs_ref() is None and session.vector_calls[-1].outputs_ref() is None
    assert new[1].shape() == [1, 3, 4]
    assert new[1].pointer != old[1].pointer
    np.testing.assert_array_equal(old[1].array, [[[0, 1, 2, 3]]])
    np.testing.assert_array_equal(new[1].array, [[[0, 1, 2, 3], [4, 5, 6, 7], [4, 5, 6, 7]]])
    np.testing.assert_array_equal(new[2].numpy(), 3)
    old_input_refs = session.vector_calls[-1].input_refs
    del old
    gc.collect()
    assert all(item() is None for item in old_input_refs)


def test_numpy_inputs_are_owned_and_preserve_noncontiguous_data(fake_cuda_io):
    array = np.arange(8, dtype=np.float32)[::2]
    scalar = np.array(5, np.int64)

    def compute(feed):
        assert not np.shares_memory(feed["array"], array)
        assert not np.shares_memory(feed["scalar"], scalar)
        assert feed["scalar"].shape == ()
        return {"audio": feed["array"] + feed["scalar"], "new_scalar": feed["scalar"]}

    session = FakeSession([node("array", "cpu"), node("scalar", "cpu", dtype=np.int64)],
                          [node("audio", "cpu"), node("new_scalar", "cpu", (), np.int64)], compute)
    manifest = ({"input_name": "scalar", "output_name": "new_scalar", "dtype": "int64"},)
    bound = io.BoundSession(session, "array", "audio", manifest=manifest)
    result, state = bound.run(array, (scalar,))
    np.testing.assert_array_equal(result.numpy(), [5, 7, 9, 11])
    np.testing.assert_array_equal(state.numpy(), 5)


def test_native_vector_keeps_returned_ortvalues_alive():
    # Test native ownership on CPU.
    value = ort.OrtValue.ortvalue_from_shape_and_type((1, 2), np.float32)
    value.update_inplace(np.array([[3, 4]], np.float32))
    vector = io.OrtValueVector()
    vector.push_back(value._get_c_value())
    retained = ort.OrtValue(vector[0])
    del value, vector
    gc.collect()
    np.testing.assert_array_equal(retained.numpy(), [[3, 4]])


def test_raw_views_preserve_shape_offset_and_allocation_lifetime(fake_cuda_io):
    buffer = io.CudaLatentBuffer(3, 32)
    allocation = buffer.allocation
    assert buffer.capacity == 3
    for index in range(buffer.capacity):
        slot = buffer.slot(index)
        decoder_input = buffer.decoder_input(index + 1)
        assert slot.allocation is decoder_input.allocation is allocation
        assert buffer.slot(index) is slot
        assert slot.shape == (1, 32)
        assert slot.data_ptr() == allocation.pointer + index * 32 * 4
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
    for shape in ((), (1, 0), (-1, 32), (1, 97)):
        with pytest.raises(ValueError):
            io.CudaView(allocation, shape)
    for offset in (-4, 1, 3 * 32 * 4):
        with pytest.raises(ValueError):
            io.CudaView(allocation, (1, 32), offset)
    with pytest.raises(ValueError):
        io.CudaAllocation(FakeOrtValue(np.zeros((1, 32), np.float32), "cpu"))
    with pytest.raises(ValueError):
        io.CudaAllocation(FakeOrtValue(np.zeros((1, 32), np.int64), "cuda"))


def test_raw_view_retains_its_owner_until_view_is_released(fake_cuda_io):
    buffer = io.CudaLatentBuffer(3, 32)
    view = buffer.slot(2)
    owner = weakref.ref(buffer.allocation.owner)
    pointer = owner().pointer
    del buffer
    gc.collect()
    assert owner() is not None
    assert view.data_ptr() == pointer + 2 * 32 * 4
    del view
    gc.collect()
    assert owner() is None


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


@pytest.fixture
def mimi_states():
    # State counts from the pinned FP32 Mimi manifest.
    return state_manifest(["float32"] * 16 + ["bool"] * 8 + ["int64"] * 2)


def fake_mimi(manifest):
    return FakeSession([node("latent", "cuda"), *state_nodes(manifest, "input_name")],
                       [node("audio", "cuda"), *state_nodes(manifest, "output_name")])


def test_recurrent_state_targets_follow_the_next_input_device(fake_cuda_io, mimi_states):
    session = fake_mimi(mimi_states)
    session.inputs.reverse()
    session.input_info.reverse()
    session.outputs.reverse()
    session.output_info.reverse()
    adapter = io.BoundSession(session, "latent", "audio", manifest=mimi_states)
    assert device_names(adapter._output_devices) == ("cpu",) + ("cuda",) * 24 + ("cpu",) * 2
    assert adapter._output_names == ("audio", *(m["output_name"] for m in mimi_states))
    assert adapter._input_names == ("latent", *(m["input_name"] for m in mimi_states))

    buffer = io.CudaLatentBuffer(3, 32)
    initial = [np.zeros(item["shape"], DTYPES[item["dtype"]]) for item in mimi_states]
    states = tuple(initial)
    FakeOrtValue.metadata_calls.clear()
    for count in (1, 3, 2, 1):
        _, *states = adapter.run(buffer.decoder_input(count), states)
    assert all(call.input_names is adapter._input_names and call.output_names is adapter._output_names
               for call in session.vector_calls)
    assert not FakeOrtValue.metadata_calls


@pytest.mark.parametrize("case, match", [
    ("changed_state_device", "changes device across ONNX runs"),
    ("cpu_float_state", "FP32 recurrent state"),
    ("cpu_text_output", "floating-point intermediates must remain on CUDA"),
    ("extra_input", "ONNX inputs do not match the pinned bundle manifest"),
    ("changed_input", "ONNX inputs do not match the pinned bundle manifest"),
    ("extra_output", "do not match the pinned bundle manifest"),
    ("changed_manifest", "do not match the pinned bundle manifest"),
    ("incorrect_cuda_device", "Unexpected ONNX memory placement"),
])
def test_bad_state_or_intermediate_placement_fails_startup(fake_cuda_io, mimi_states, case, match):
    session = fake_mimi(mimi_states)
    primary_input, primary_output = "latent", "audio"
    if case == "changed_state_device":
        session.output_info[1] = memory_info(node("state", "cpu"))
    elif case == "cpu_float_state":
        session.input_info[1] = session.output_info[1] = memory_info(node("state", "cpu"))
    elif case == "cpu_text_output":
        session = FakeSession([node("token_ids", "cuda", dtype=np.int64)],
                              [node("text_embeddings", "cpu")])
        primary_input, primary_output, mimi_states = "token_ids", "text_embeddings", ()
    elif case == "extra_input":
        extra = node("unexpected", "cuda")
        session.inputs.append(extra)
        session.input_info.append(memory_info(extra))
    elif case == "changed_input":
        session.inputs[1].name = "unexpected_state"
    elif case == "extra_output":
        extra = node("unexpected", "cuda")
        session.outputs.append(extra)
        session.output_info.append(memory_info(extra))
    elif case == "changed_manifest":
        session.outputs[1].name = "unexpected_state"
    else:
        session.input_info[0] = ort.OrtMemoryInfo("Cuda", ort.OrtAllocatorType.ORT_DEVICE_ALLOCATOR,
                                                  1, ort.OrtMemType.DEFAULT)
    with pytest.raises(RuntimeError, match=match):
        io.BoundSession(session, primary_input, primary_output, manifest=mimi_states)
