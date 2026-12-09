"""CUDA-resident I/O for text conditioning and Mimi decoding."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import chain

import numpy as np
import onnxruntime as ort
from onnxruntime.capi.onnxruntime_pybind11_state import OrtValueVector

from ._cuda import CUDA_DEVICE_ID


@dataclass(frozen=True)
class CudaAllocation:
    owner: ort.OrtValue
    nbytes: int = field(init=False)
    pointer: int = field(init=False)

    def __post_init__(self) -> None:
        if self.owner.device_name() != "cuda" or self.owner.data_type() != "tensor(float)":
            raise ValueError("A CUDA allocation requires a CUDA FP32 OrtValue")
        object.__setattr__(self, "nbytes", self.owner.tensor_size_in_bytes())
        object.__setattr__(self, "pointer", self.owner.data_ptr())


@dataclass(frozen=True)
class CudaView:
    """An FP32 view that keeps its CUDA allocation alive."""

    allocation: CudaAllocation
    shape: tuple[int, ...]
    offset: int = 0  # Byte offset

    def __post_init__(self) -> None:
        count = math.prod(self.shape)
        if (not self.shape or any(n <= 0 for n in self.shape)
                or self.offset < 0 or self.offset % 4
                or self.offset + 4 * count > self.allocation.nbytes):
            raise ValueError("CUDA view is outside its FP32 allocation")

    def data_ptr(self) -> int:
        return self.allocation.pointer + self.offset


class CudaLatentBuffer:
    """Buffer sampled latents on CUDA; Mimi reads the filled prefix."""

    def __init__(self, chunk_frames: int, latent_dim: int) -> None:
        self.capacity = max(1, chunk_frames)
        owner = ort.OrtValue.ortvalue_from_shape_and_type(
            (1, self.capacity, latent_dim), np.float32, "cuda", CUDA_DEVICE_ID
        )
        self.allocation = CudaAllocation(owner)
        self._slots = tuple(
            CudaView(self.allocation, (1, latent_dim), index * latent_dim * 4)
            for index in range(self.capacity)
        )
        self._decoder_inputs = tuple(
            CudaView(self.allocation, (1, count, latent_dim))
            for count in range(1, self.capacity + 1)
        )

    def slot(self, index: int) -> CudaView:
        if not 0 <= index < self.capacity:
            raise ValueError("Latent buffer slot is out of bounds")
        return self._slots[index]

    def decoder_input(self, count: int) -> CudaView:
        if not 1 <= count <= self.capacity:
            raise ValueError("Invalid number of pending decoder frames")
        return self._decoder_inputs[count - 1]


def _memory_device(info: ort.OrtMemoryInfo) -> str:
    if info.name == "Cuda" and info.device_id == CUDA_DEVICE_ID:
        return "cuda"
    if info.name in ("Cpu", "CudaPinned"):
        return "cpu"
    raise RuntimeError(f"Unexpected ONNX memory placement: {info.name}, device {info.device_id}")


class BoundSession:
    """Bind dynamic text and Mimi outputs to their required memory devices."""

    def __init__(self, session: ort.InferenceSession, primary_input: str, primary_output: str, *,
                 manifest: Sequence[dict] = ()) -> None:
        self.session = session
        self.input_devices = {
            arg.name: _memory_device(info)
            for arg, info in zip(session.get_inputs(), session.get_input_memory_infos(), strict=True)
        }
        output_devices = {
            arg.name: _memory_device(info)
            for arg, info in zip(session.get_outputs(), session.get_output_memory_infos(), strict=True)
        }
        # Requests use manifest order, not graph I/O order.
        self._input_names = (primary_input, *(state["input_name"] for state in manifest))
        self._output_names = (primary_output, *(state["output_name"] for state in manifest))
        if len(self._input_names) != len(self.input_devices) or self.input_devices.keys() != set(self._input_names):
            raise RuntimeError("ONNX inputs do not match the pinned bundle manifest")
        if len(self._output_names) != len(output_devices) or output_devices.keys() != set(self._output_names):
            raise RuntimeError("ONNX outputs do not match the pinned bundle manifest")

        if primary_output != "audio" and output_devices[primary_output] != "cuda":
            raise RuntimeError("Gapiring floating-point intermediates must remain on CUDA")
        # Cache only names and native OrtDevices, not recurrent values.
        cpu_device = ort.OrtDevice.make("cpu", CUDA_DEVICE_ID)._get_c_device()
        self._cuda_device = ort.OrtDevice.make("cuda", CUDA_DEVICE_ID)._get_c_device()
        targets = [cpu_device if primary_output == "audio" else self._cuda_device]
        for state in manifest:
            input_name, output_name = state["input_name"], state["output_name"]
            device = self.input_devices[input_name]
            if output_devices[output_name] != device:
                raise RuntimeError(f"Recurrent state {input_name} changes device across ONNX runs")
            if state["dtype"] == "float32" and device != "cuda":
                raise RuntimeError(f"FP32 recurrent state {input_name} is not on CUDA")
            targets.append(self._cuda_device if device == "cuda" else cpu_device)
        self._output_devices = tuple(targets)
        self._run_options = ort.RunOptions()

    def run(self, primary: np.ndarray | ort.OrtValue | CudaView,
            states: Sequence[np.ndarray | ort.OrtValue | CudaView] = ()) -> list[ort.OrtValue]:
        if len(states) + 1 != len(self._input_names):
            raise ValueError("Recurrent state count does not match the pinned bundle manifest")
        inputs = OrtValueVector()
        inputs.reserve(len(self._input_names))
        push = inputs.push_back
        for value in chain((primary,), states):
            if isinstance(value, ort.OrtValue):
                # Copy reference-counted handles, not tensor data.
                push(value._get_c_value())
            elif isinstance(value, CudaView):
                # Borrow the CUDA pointer; arguments keep its allocation alive.
                inputs.push_back_batch(
                    [value.allocation.owner], [value.data_ptr()], [np.float32],
                    [value.shape], [self._cuda_device],
                )
            else:
                # Use ORT-owned memory; aliased outputs may outlive NumPy inputs.
                host_value = ort.OrtValue.ortvalue_from_shape_and_type(value.shape, value.dtype.type)
                host_value.update_inplace(value)
                push(host_value._get_c_value())

        # Fresh vectors support dynamic shapes without retaining old recurrent states.
        outputs = OrtValueVector()
        self.session.run_with_ortvaluevector(
            self._run_options, self._input_names, inputs,
            self._output_names, outputs, self._output_devices,
        )
        return [ort.OrtValue(outputs[i]) for i in range(len(outputs))]
