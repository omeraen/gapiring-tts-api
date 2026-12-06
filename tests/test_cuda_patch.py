from __future__ import annotations

import ctypes
import logging
import sys
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import onnxruntime as ort
import pytest
import tokenizers
from gapiring import _cuda as cuda, engine
from onnxruntime.capi.onnxruntime_pybind11_state import NoSuchFile

CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"
GRAPHS = ("text_conditioner", "flow_lm_main", "flow_lm_flow", "mimi_decoder")
SESSION_ATTRS = ("text_cond", "main", "flow", "dec")
GRAPH_PATH = Path("graph.onnx")


class FakeOptions:
    def __init__(self):
        self.config = {}

    def add_session_config_entry(self, key, value):
        self.config[key] = value


class FakeRuntime:
    def __init__(self):
        self.versions = {"onnxruntime-gpu": "1.32.0"}
        self.device_count = 1
        self.cuda_status = 0
        self.reported_providers = [CUDA, CPU]
        self.reported_options = {"device_id": "0", "use_tf32": "0"}
        self.reported_cuda_nodes = 1
        self.ort = SimpleNamespace(
            __version__="1.32.0",
            __file__="/test/onnxruntime/__init__.py",
            cuda_version="13.0",
            get_available_providers=Mock(return_value=[CUDA, CPU]),
            preload_dlls=Mock(),
            InferenceSession=Mock(side_effect=self.create_session),
        )
        self.cudart = SimpleNamespace(
            cudaGetDeviceCount=Mock(side_effect=self.get_device_count),
            cudaGetErrorString=Mock(return_value=b"CUDA driver version is insufficient"),
        )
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
        return self.cuda_status

    def create_session(self, path, opt, *, providers, enable_fallback):
        sess = Mock()
        sess.get_providers.return_value = self.reported_providers
        sess.get_provider_options.return_value = {CPU: {}}
        if self.reported_options is not None:
            sess.get_provider_options.return_value[CUDA] = dict(self.reported_options)
        sess.get_provider_graph_assignment_info.return_value = [
            SimpleNamespace(ep_name=CUDA, get_nodes=Mock(return_value=[None] * self.reported_cuda_nodes)),
            SimpleNamespace(ep_name=CPU, get_nodes=Mock(return_value=[SimpleNamespace(op_type="Shape")])),
        ]
        return sess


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


@pytest.fixture
def engine_setup(monkeypatch):
    calls = Mock()
    sessions = tuple(object() for _ in GRAPHS)
    calls.create_session.side_effect = sessions
    monkeypatch.setattr(engine, "ort", SimpleNamespace(
        SessionOptions=FakeOptions,
        GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL="all"),
    ))
    monkeypatch.setattr(engine, "require_cuda", calls.require_cuda)
    monkeypatch.setattr(engine, "create_session", calls.create_session)
    monkeypatch.setattr(engine, "CudaIO", calls.create_io)
    monkeypatch.setattr(tokenizers, "Tokenizer", SimpleNamespace(from_file=Mock()))
    return SimpleNamespace(calls=calls, sessions=sessions)


def test_library_check_in_build_needs_no_gpu(runtime, monkeypatch):
    runtime.device_count = 0
    ldd = Mock(return_value=SimpleNamespace(returncode=0, stdout="\tlibcuda.so.1 => not found\n", stderr=""))
    monkeypatch.setattr(cuda, "subprocess", SimpleNamespace(run=ldd))
    assert cuda.check_libraries(allow_missing_driver=True) is runtime.cudart
    runtime.ort.preload_dlls.assert_called_once_with(directory="")
    assert runtime.ctypes.CDLL.call_args_list == [call("libcudart.so.13")]
    assert ldd.call_args.args[0] == ["ldd", "/test/onnxruntime/capi/libonnxruntime_providers_cuda.so"]
    runtime.cudart.cudaGetDeviceCount.assert_not_called()
    with pytest.raises(RuntimeError, match="0 CUDA device"):
        cuda.require_cuda()
    runtime.cudart.cudaGetDeviceCount.assert_called_once()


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


def test_require_cuda_does_not_cache_failure(runtime):
    runtime.cuda_status = 35
    with pytest.raises(RuntimeError, match="CUDA driver version is insufficient"):
        cuda.require_cuda()
    runtime.cuda_status = 0
    assert cuda.require_cuda() is runtime.cudart
    assert cuda.require_cuda() is runtime.cudart
    assert runtime.ort.preload_dlls.call_count == 2
    assert runtime.cudart.cudaGetDeviceCount.call_count == 2


def test_create_session_uses_strict_cuda_configuration(runtime, caplog):
    options = FakeOptions()
    caplog.set_level(logging.INFO, logger=cuda.logger.name)
    session = cuda.create_session(GRAPH_PATH, options)

    runtime.ort.InferenceSession.assert_called_once_with(
        str(GRAPH_PATH), options,
        providers=[(CUDA, {"device_id": 0, "use_tf32": 0}), CPU], enable_fallback=False,
    )
    session.get_providers.assert_called_once_with()
    session.get_provider_options.assert_called_once_with()
    session.get_provider_graph_assignment_info.assert_called_once_with()
    cuda_subgraph, cpu_subgraph = session.get_provider_graph_assignment_info.return_value
    cuda_subgraph.get_nodes.assert_called_once_with()
    cpu_subgraph.get_nodes.assert_not_called()
    assert any(
        all(detail in message for detail in (GRAPH_PATH.name, CUDA, "device_id=0", "use_tf32=0"))
        for message in caplog.messages
    )


@pytest.mark.parametrize("providers", [[CPU], [CPU, CUDA]], ids=["cpu-only", "cpu-first"])
def test_create_session_rejects_non_cuda_primary_provider(runtime, providers):
    runtime.reported_providers = providers
    with pytest.raises(RuntimeError, match=r"graph\.onnx: expected CUDA as the primary"):
        cuda.create_session(GRAPH_PATH, FakeOptions())


@pytest.mark.parametrize("options, message", [
    ({"device_id": "0", "use_tf32": "1"}, "use_tf32"),
    ({"device_id": "2", "use_tf32": "0"}, "device_id"),
    ({"device_id": "0"}, "use_tf32"),
    ({"use_tf32": "0"}, "device_id"),
    (None, "device_id"),
])
def test_create_session_rejects_missing_or_unexpected_provider_options(runtime, options, message):
    runtime.reported_options = options
    with pytest.raises(RuntimeError, match=rf"graph\.onnx: CUDA provider {message}="):
        cuda.create_session(GRAPH_PATH, FakeOptions())


def test_create_session_rejects_registered_but_unused_cuda(runtime):
    runtime.reported_cuda_nodes = 0
    with pytest.raises(RuntimeError, match=r"graph\.onnx has no nodes assigned to CUDAExecutionProvider"):
        cuda.create_session(GRAPH_PATH, FakeOptions())


def test_cuda_initialization_error_names_the_graph(runtime):
    runtime.ort.InferenceSession.side_effect = RuntimeError("CUDA out of memory")
    with pytest.raises(RuntimeError, match=r"graph\.onnx: CUDA session initialization failed: CUDA out of memory"):
        cuda.create_session(GRAPH_PATH, FakeOptions())


def test_engine_initializes_exactly_four_cuda_sessions(engine_setup, bundle):
    tts = engine.PocketONNX(bundle)
    calls = engine_setup.calls
    options = calls.create_session.call_args_list[0].args[1]
    assert options.config == {"session.record_ep_graph_assignment_info": "1"}
    assert calls.mock_calls == [
        call.require_cuda(),
        *(call.create_session(bundle / f"{graph}.onnx", options) for graph in GRAPHS),
        call.create_io(*engine_setup.sessions, tts.meta),
    ]
    assert tuple(getattr(tts, attr) for attr in SESSION_ATTRS) == engine_setup.sessions
    assert tts._io is calls.create_io.return_value


def test_engine_rejects_missing_fp32_graph_without_int8_fallback(engine_setup, bundle, monkeypatch):
    first = bundle / f"{GRAPHS[0]}.onnx"
    graph = GRAPHS[1]
    missing = bundle / f"{graph}.onnx"
    missing.unlink()
    (bundle / f"{graph}_int8.onnx").touch()

    monkeypatch.setattr(engine, "ort", ort)

    def create_session(path, opt):
        if path == first:
            return engine_setup.sessions[0]
        return cuda.create_session(path, opt)

    engine_setup.calls.create_session.side_effect = create_session
    with pytest.raises(RuntimeError) as exc:
        engine.PocketONNX(bundle)
    assert isinstance(exc.value.__cause__, NoSuchFile)
    assert str(missing) in str(exc.value)
    assert [invocation.args[0] for invocation in engine_setup.calls.create_session.call_args_list] == [first, missing]
    engine_setup.calls.create_io.assert_not_called()


def test_engine_checks_cuda_before_creating_any_sessions(engine_setup, bundle):
    failure = RuntimeError("Preflight failed")
    engine_setup.calls.require_cuda.side_effect = failure
    with pytest.raises(RuntimeError) as exc:
        engine.PocketONNX(bundle)
    assert exc.value is failure
    assert engine_setup.calls.mock_calls == [call.require_cuda()]


def test_engine_propagates_cuda_io_initialization_error(engine_setup, bundle):
    failure = RuntimeError("I/O initialization failed")
    engine_setup.calls.create_io.side_effect = failure
    with pytest.raises(RuntimeError) as exc:
        engine.PocketONNX(bundle)
    assert exc.value is failure


@pytest.mark.parametrize("args, expected", [
    ([], call.require_cuda()),
    (["--libraries-only"], call.check_libraries(allow_missing_driver=True)),
    (["--smoke"], call.smoke("Assalomu alaykum, bu ovoz sinovi.")),
    (["--smoke", "--text", "Salom!"], call.smoke("Salom!")),
], ids=["device", "libraries", "smoke", "custom-text"])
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
    output = capsys.readouterr()
    if status == 0:
        assert "OK: 1 PCM16 samples" in output.out
    else:
        assert "empty or silent PCM16 audio" in output.err

