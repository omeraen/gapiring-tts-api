from __future__ import annotations

import ctypes
import sys
from importlib import metadata
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from gapi_tts import _cuda as cuda

CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"


class FakeRuntime:
    def __init__(self):
        self.versions = {"onnxruntime-gpu": "1.32.0"}
        self.device_count = 1
        self.ort = SimpleNamespace(
            __version__="1.32.0",
            __file__="/test/onnxruntime/__init__.py",
            cuda_version="13.0",
            get_available_providers=Mock(return_value=[CUDA, CPU]),
            preload_dlls=Mock(),
        )
        self.cudart = SimpleNamespace(cudaGetDeviceCount=Mock(side_effect=self.get_device_count))
        self.ctypes = SimpleNamespace(
            CDLL=Mock(side_effect=self.load_library),
            c_int=ctypes.c_int,
            c_char_p=ctypes.c_char_p,
            POINTER=ctypes.POINTER,
            byref=ctypes.byref,
        )
        self.metadata = SimpleNamespace(
            version=Mock(side_effect=self.version),
            PackageNotFoundError=metadata.PackageNotFoundError,
        )

    def version(self, name):
        try:
            return self.versions[name]
        except KeyError:
            raise metadata.PackageNotFoundError(name) from None

    def load_library(self, path):
        return self.cudart if path == "libcudart.so.13" else object()

    def get_device_count(self, out):
        ctypes.cast(out, ctypes.POINTER(ctypes.c_int)).contents.value = self.device_count
        return 0

@pytest.fixture
def runtime(monkeypatch):
    cuda.require_cuda.cache_clear()
    fake = FakeRuntime()
    monkeypatch.setattr(cuda, "ort", fake.ort)
    monkeypatch.setattr(cuda, "metadata", fake.metadata)
    monkeypatch.setattr(cuda, "ctypes", fake.ctypes)
    try:
        yield fake
    finally:
        cuda.require_cuda.cache_clear()


def test_library_check_in_build_needs_no_gpu(runtime, monkeypatch):
    runtime.device_count = 0
    ldd = Mock(return_value=SimpleNamespace(returncode=0, stdout="\tlibcuda.so.1 => not found\n", stderr=""))
    monkeypatch.setattr(cuda, "subprocess", SimpleNamespace(run=ldd))
    assert cuda.check_libraries(allow_missing_driver=True) is runtime.cudart
    runtime.ort.preload_dlls.assert_called_once_with(directory="")
    assert runtime.ctypes.CDLL.call_args_list == [call("libcudart.so.13")]
    assert ldd.call_args.args[0] == ["ldd", "/test/onnxruntime/capi/libonnxruntime_providers_cuda.so"]
    runtime.cudart.cudaGetDeviceCount.assert_not_called()


def test_build_rejects_missing_cuda_or_cudnn_libraries(runtime, monkeypatch):
    ldd = Mock(return_value=SimpleNamespace(
        returncode=0, stdout="libcuda.so.1 => not found\nlibcudnn.so.9 => not found\n", stderr="",
    ))
    monkeypatch.setattr(cuda, "subprocess", SimpleNamespace(run=ldd))
    with pytest.raises(RuntimeError, match=r"Unresolved CUDA provider dependencies: libcudnn\.so\.9"):
        cuda.check_libraries(allow_missing_driver=True)
    runtime.ctypes.CDLL.assert_not_called()


def test_runtime_rejects_unloadable_cuda_libraries(runtime):
    failure = OSError("libcuda.so.1: cannot open shared object file")
    runtime.ctypes.CDLL.side_effect = failure
    with pytest.raises(RuntimeError, match=r"CUDA provider libraries failed to load: libcuda\.so\.1") as exc:
        cuda.require_cuda()
    assert exc.value.__cause__ is failure
    runtime.cudart.cudaGetDeviceCount.assert_not_called()


@pytest.mark.parametrize("case, message", [
    ("cpu_also_installed", "CPU-only onnxruntime"),
    ("gpu_not_installed", "onnxruntime-gpu distribution is not installed"),
    ("version_mismatch", "does not match onnxruntime-gpu"),
    ("cuda12", "not the required CUDA 13.x build"),
    ("no_cuda_provider", "has no CUDAExecutionProvider"),
])
def test_invalid_ort_installation_stops_before_loading_libraries(runtime, case, message):
    if case == "cpu_also_installed":
        runtime.versions["onnxruntime"] = "1.32.0"
    elif case == "gpu_not_installed":
        runtime.versions.clear()
    elif case == "version_mismatch":
        runtime.ort.__version__ = "1.31.1"
    elif case == "cuda12":
        runtime.ort.cuda_version = "12.8"
    elif case == "no_cuda_provider":
        runtime.ort.get_available_providers.return_value = [CPU]
    with pytest.raises(RuntimeError, match=message):
        cuda.check_libraries()
    runtime.ort.preload_dlls.assert_not_called()
    runtime.ctypes.CDLL.assert_not_called()


def test_require_cuda_caches_success(runtime):
    for _ in range(3):
        assert cuda.require_cuda() is runtime.cudart
    assert runtime.metadata.version.call_args_list == [call("onnxruntime"), call("onnxruntime-gpu")]
    runtime.ort.preload_dlls.assert_called_once_with(directory="")
    assert runtime.ctypes.CDLL.call_args_list == [
        call("/test/onnxruntime/capi/libonnxruntime_providers_cuda.so"),
        call("libcudart.so.13"),
    ]
    runtime.cudart.cudaGetDeviceCount.assert_called_once()


def test_device_probe_failure_reports_cuda_error(runtime, monkeypatch):
    runtime.cudart.cudaGetDeviceCount.side_effect = None
    runtime.cudart.cudaGetDeviceCount.return_value = 35
    runtime.cudart.cudaGetErrorString = Mock(return_value=b"insufficient CUDA driver")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="insufficient CUDA driver") as exc:
        cuda.require_cuda()
    assert "CUDA_VISIBLE_DEVICES='0'" in str(exc.value)
    assert "code 35" in str(exc.value)


def test_failed_probe_is_not_cached(runtime):
    runtime.device_count = 0
    with pytest.raises(RuntimeError, match="0 CUDA device"):
        cuda.require_cuda()
    runtime.device_count = 1
    assert cuda.require_cuda() is runtime.cudart
    assert runtime.cudart.cudaGetDeviceCount.call_count == 2


@pytest.mark.parametrize("args, expected", [
    ([], call.require_cuda()),
    (["--libraries-only"], call.check_libraries(allow_missing_driver=True)),
], ids=["device", "libraries"])
def test_cuda_diagnostic_modes(monkeypatch, args, expected):
    from scripts import check_gapiring_cuda as diagnostic

    calls = Mock()
    monkeypatch.setattr(cuda, "check_libraries", calls.check_libraries)
    monkeypatch.setattr(cuda, "require_cuda", calls.require_cuda)
    monkeypatch.setattr(diagnostic, "smoke", calls.smoke)
    monkeypatch.setattr(sys, "argv", ["check_gapiring_cuda", *args])
    assert diagnostic.main() == 0
    assert calls.mock_calls == [expected]


@pytest.mark.parametrize("pcm, status", [(b"\x01\x00", 0), (b"", 1), (b"\x00\x00", 1)],
                         ids=["audio", "empty", "silent"])
def test_smoke_uses_application_synthesis(monkeypatch, capsys, pcm, status):
    from gapi_tts.schemas import SpeechRequest
    from gapi_tts.synthesis import Synthesizer
    from scripts import check_gapiring_cuda as diagnostic

    plan = object()
    synth = SimpleNamespace(
        prepare=Mock(return_value=plan),
        stream_pcm=Mock(return_value=(chunk for chunk in (pcm,) if chunk)),
        close=Mock(),
    )
    load = Mock(return_value=synth)
    monkeypatch.setattr(Synthesizer, "load", load)
    monkeypatch.setattr(sys, "argv", ["check_gapiring_cuda", "--smoke", "--text", "Salom!"])

    assert diagnostic.main() == status
    load.assert_called_once_with()
    request = synth.prepare.call_args.args[0]
    assert isinstance(request, SpeechRequest)
    assert request.input == "Salom!" and request.response_format == "pcm"
    synth.prepare.assert_called_once_with(request, max_input_chars=len("Salom!"))
    synth.stream_pcm.assert_called_once_with(plan)
    synth.close.assert_called_once_with()
    output = capsys.readouterr()
    if status == 0:
        assert "OK: 1 PCM16 samples" in output.out
    else:
        assert "empty or silent PCM16 audio" in output.err

