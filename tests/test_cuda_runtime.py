"""Host-side guards for the CUDA Graph engine (no GPU initialization)."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
from gapiring.engine import tags_for
from onnxruntime.capi.onnxruntime_pybind11_state import NoSuchFile

from gapi_tts import cuda_runtime as runtime
from gapi_tts.config import MODEL_REVISION
from gapi_tts.schemas import SpeechRequest
from gapi_tts.synthesis import Synthesizer


@pytest.fixture
def model():
    engine = runtime.CudaGraphPocketONNX.__new__(runtime.CudaGraphPocketONNX)
    engine.meta = {
        "voice_shapes": {"f1": [1, 65, 1024], "m1": [1, 65, 1024]},
        "tokens_per_second_estimate": 1.5,
        "gen_seconds_padding": 2.0,
        "frame_rate": 12.5,
    }
    engine._owner_thread = get_ident()
    engine._closed = engine._active = False
    engine._buckets = {}
    engine._manifest = ()
    engine._heads, engine._head_size = 16, 64
    engine._stream = Mock()
    return engine


def test_context_limit_includes_voice_text_and_original_generation_budget(model):
    # A 200-character fragment may contain ~800 byte-fallback IDs.
    assert model._request_limits([1] * 804, "f1") == (6725, 7594)
    assert model._request_limits([1] * 868, "m1") == (7258, 8191)
    with pytest.raises(ValueError, match="maximum is 8192"):
        model._request_limits([1] * 869, "f1")
    with pytest.raises(ValueError, match="no tokens"):
        model._request_limits([], "f1")


def test_context_preflight_performs_no_gpu_operations(model):
    model.tokens = Mock(return_value=[1] * 12)
    with ThreadPoolExecutor(max_workers=1) as pool:
        context = pool.submit(model.validate_context, "Salom!", "tags", "f1").result()
    assert context == ((1,) * 12, 125, 202)
    model.tokens.assert_called_once_with("Salom!", "tags")
    assert not model._buckets
    assert not model._stream.mock_calls


def test_capacity_buckets_never_rebind_existing_allocations(model, monkeypatch):
    create = Mock(side_effect=lambda capacity, *_: SimpleNamespace(
        capacity=capacity, owner=SimpleNamespace(tensor_size_in_bytes=lambda: 1),
    ))
    monkeypatch.setattr(runtime, "_CacheBucket", create)
    for lower, upper in zip((0, *runtime.CACHE_CAPACITIES[:-1]), runtime.CACHE_CAPACITIES, strict=True):
        cache = model._cache_for(lower + 1)
        assert cache.capacity == upper
        assert model._cache_for(upper) is cache
    assert create.call_count == len(runtime.CACHE_CAPACITIES)
    assert model.cache_capacities == runtime.CACHE_CAPACITIES
    with pytest.raises(ValueError, match="exceeds"):
        model._cache_for(runtime.MAX_CACHE_CAPACITY + 1)


def test_last_cache_position_checked_before_launch():
    cache = runtime._CacheBucket.__new__(runtime._CacheBucket)
    cache.capacity = 256
    cache.position = 255
    cache.check_space(1)
    with pytest.raises(ValueError, match="overflow"):
        cache.check_space(2)
    cache.position = 256
    with pytest.raises(ValueError, match="overflow"):
        cache.check_space(1)
    cache.position = -1
    with pytest.raises(ValueError, match="overflow"):
        cache.check_space(1)


def test_cuda_graph_options_distinguish_prefill_and_capture():
    prefill = runtime._run_options(-1)
    decode = runtime._run_options(256, asynchronous=True)
    assert prefill.get_run_config_entry("gpu_graph_id") == "-1"
    assert decode.get_run_config_entry("gpu_graph_id") == "256"
    assert decode.get_run_config_entry("disable_synchronize_execution_providers") == "1"


def test_inference_thread_affinity(model):
    model._check_open()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError, match="owning thread"):
            pool.submit(model._check_open).result()


@pytest.fixture
def streaming_model(model):
    model.meta.update(temperature=0.3, mimi_state_manifest=[], eos_threshold=-4.0,
                      min_frames_before_eos=6, fade_in_samples=120)
    model.ldim = 32
    model.tokens = Mock(return_value=[1])
    model._request_limits = Mock(return_value=(2, 68))
    model._prefill_request = Mock()
    model._decode_step = Mock(return_value=-10.0)
    model._sample = Mock()
    model._trace = Mock()
    model._sequence = Mock()
    model._latent_buffer = Mock(capacity=3)
    model._latent_buffer.slot.return_value = Mock()
    model._decoder = SimpleNamespace(
        run=Mock(side_effect=lambda _latent, _states: [SimpleNamespace(numpy=lambda: np.zeros(1920, np.float32))]),
    )
    return model


def test_synthesis_plan_reuses_each_fragment_context(streaming_model, payload):
    model = streaming_model
    fragments = (" ".join(["Salom"] * 32) + ".", " ".join(["Xayr"] * 39) + ".", "Qalaysiz?")
    contexts = (
        ((1, 2), 41, 108),
        ((3,), 33, 99),
        ((4, 5, 6), 50, 118),
    )
    model.tokens.side_effect = [list(ids) for ids, _, _ in contexts]
    model._request_limits = Mock(wraps=runtime.CudaGraphPocketONNX._request_limits.__get__(model))
    payload.update(input=" ".join(fragments), voice="m1", normalize=None)
    synth = Synthesizer(model)
    plan = synth.prepare(SpeechRequest.model_validate(payload), 4096)
    assert plan.fragments == fragments
    assert plan.contexts == contexts
    assert not model._prefill_request.called
    assert not model._stream.mock_calls

    caches = tuple(object() for _ in contexts)
    model._prefill_request.side_effect = caches
    assert list(synth.stream_pcm(plan))
    assert model.tokens.call_args_list == [call(text, tags_for("assistant", "warm")) for text in fragments]
    assert model._request_limits.call_args_list == [call(ids, "m1") for ids, _, _ in contexts]
    assert model._prefill_request.call_args_list == [call(ids, "m1", required) for ids, _, required in contexts]
    assert model._decode_step.call_args_list == [
        call(cache) for cache, (_, max_gen, _) in zip(caches, contexts, strict=True) for _ in range(max_gen)
    ]


def test_stream_cancel_synchronizes_and_releases_state(streaming_model):
    model = streaming_model
    gen = model.stream("Salom!", "", "f1")
    assert next(gen).size == 1920
    assert model._active
    concurrent = model.stream("Boshqa", "", "m1")
    with pytest.raises(RuntimeError, match="Concurrent CUDA Graph streams"):
        next(concurrent)
    with pytest.raises(RuntimeError, match="active synthesis generator"):
        model.close()
    gen.close()
    assert not model._active
    model._stream.synchronize.assert_called_once_with()
    assert len(list(model.stream("Salom!", "", "f1"))) == 2
    assert not model._active


@pytest.mark.parametrize("operation", ["_prefill_request", "_decode_step", "_sample", "decoder"])
def test_stream_failure_synchronizes_and_releases_state(streaming_model, operation):
    model = streaming_model
    method = model._decoder.run if operation == "decoder" else getattr(model, operation)
    original = method.side_effect
    failure = RuntimeError("CUDA run failed")
    method.side_effect = failure
    with pytest.raises(RuntimeError) as exc:
        next(model.stream("Salom!", "", "f1"))
    assert exc.value is failure
    model._stream.synchronize.assert_called_once_with()
    assert not model._active

    method.side_effect = original
    assert len(list(model.stream("Salom!", "", "m1"))) == 2
    assert not model._active


def test_stream_sync_failure_releases_active_flag(streaming_model):
    model = streaming_model
    failure = RuntimeError("CUDA synchronization failed")
    model._stream.synchronize.side_effect = failure
    gen = model.stream("Salom!", "", "f1")
    next(gen)
    with pytest.raises(RuntimeError) as exc:
        gen.close()
    assert exc.value is failure
    assert not model._active


@pytest.mark.parametrize("prevalidate", [False, True], ids=["direct", "prevalidated"])
@pytest.mark.parametrize("text,eos_start,temperature,frames_per_chunk,repeat", [
    ("one two three four five", 5, 0.53, [1, 3, 3, 1], True),
    ("Salom", 4, 0.0, [1, 3, 3, 2], False),
    ("Salom", 0, None, [1, 3, 3], False),
], ids=["long", "short-zero-temperature", "early-eos-default-temperature"])
def test_stream_retains_rng_eos_recurrent_states_and_decoder_chunks(
    model, text, eos_start, temperature, frames_per_chunk, repeat, prevalidate,
):
    # Model only the GPU buffers and native inference results here; stream()
    # must preserve the exact original NumPy RNG, EOS, fade and chunking logic.
    ldim = model.ldim = 32
    manifest = [
        dict(input_name="state_0", dtype="float32", fill="zeros", shape=[1]),
        dict(input_name="state_1", dtype="bool", fill="ones", shape=[2]),
        dict(input_name="state_2", dtype="int64", fill="zeros", shape=[1]),
    ]
    model.meta.update(temperature=0.3, mimi_state_manifest=manifest, eos_threshold=-4.0,
                      min_frames_before_eos=2, fade_in_samples=3)
    model.tokens = Mock(return_value=[1, 2, 3])
    sequence = np.empty((1, 1, ldim), np.float32)
    chunk_buffer = np.empty((1, 3, ldim), np.float32)
    sequence_ptr, chunk_ptr, latent_bytes = 1024, 4096, ldim * 4
    model._sequence = SimpleNamespace(data_ptr=lambda: sequence_ptr)
    model._latent_buffer = SimpleNamespace(
        capacity=3,
        slot=lambda index: SimpleNamespace(data_ptr=lambda: chunk_ptr + index * latent_bytes),
        decoder_input=lambda count: chunk_buffer[:, :count, :],
    )

    consumed_sequences, noise_inputs, decoder_chunks, traces = [], [], [], []
    previous_states = []

    def prefill(ids, voice, required):
        sequence.fill(np.nan)
        return object()

    def decode_step(cache):
        consumed_sequences.append(sequence.copy())
        return 0.0 if len(consumed_sequences) - 1 >= eos_start else -10.0

    def sample(noise):
        noise_inputs.append(noise.copy())
        np.copyto(sequence[:, 0, :], noise + np.float32(0.125))

    def copy(dst, src, size):
        assert src == sequence_ptr and size == latent_bytes
        index, offset = divmod(dst - chunk_ptr, latent_bytes)
        assert 0 <= index < 3 and offset == 0
        chunk_buffer[:, index:index + 1, :] = sequence

    def decode(latent, states):
        latent = latent.copy()
        decoder_chunks.append(latent)
        if not previous_states:
            for state, expected in zip(states, (
                np.zeros(1, np.float32), np.ones(2, np.bool_), np.zeros(1, np.int64)
            ), strict=True):
                assert state.dtype == expected.dtype
                np.testing.assert_array_equal(state, expected)
        else:
            assert all(actual is previous for actual, previous in zip(states, previous_states, strict=True))
        # Each native decoder result owns fresh recurrent tensors for the
        # next chunk. The following request must initialize them anew.
        previous_states[:] = [object() for _ in manifest]
        return [SimpleNamespace(numpy=lambda: latent.reshape(-1).copy()), *previous_states]

    model._prefill_request = prefill
    model._decode_step = decode_step
    model._sample = sample
    model._stream.copy.side_effect = copy
    model._trace = lambda eos, *, sampled: traces.append((eos, sampled))
    model._decoder = SimpleNamespace(run=decode)
    seed = 17
    frames = sum(frames_per_chunk)
    rng = np.random.default_rng(seed)
    std = float(np.sqrt(model.meta["temperature"] if temperature is None else temperature))
    expected_noise = [(rng.standard_normal((1, ldim)) * std).astype(np.float32) for _ in range(frames)]
    expected_latents = [noise + np.float32(0.125) for noise in expected_noise]
    expected_audio = np.concatenate(expected_latents, axis=0).reshape(-1)
    expected_audio[:3] *= np.linspace(0, 1, 3, dtype=np.float32)

    context = model.validate_context(text, "", "f1") if prevalidate else None
    for repetition in range(2 if repeat else 1):
        for series in (consumed_sequences, noise_inputs, decoder_chunks, traces, previous_states):
            series.clear()
        audio = list(model.stream(text, "", "f1", seed=seed, temperature=temperature, context=context))
        np.testing.assert_array_equal(np.stack(noise_inputs), np.stack(expected_noise))
        # EOS mandates one final Main-only evaluation, without Flow sampling.
        assert len(consumed_sequences) == frames + 1
        assert [sampled for _, sampled in traces] == [True] * frames + [False]
        assert np.isnan(consumed_sequences[0]).all()
        for seq, previous in zip(consumed_sequences[1:], expected_latents, strict=True):
            np.testing.assert_array_equal(seq, previous[:, None, :])
        assert [chunk.shape[1] for chunk in decoder_chunks] == frames_per_chunk
        np.testing.assert_array_equal(
            np.concatenate(decoder_chunks, axis=1).reshape(frames, ldim),
            np.concatenate(expected_latents, axis=0),
        )
        assert [samples.size for samples in audio] == [count * ldim for count in frames_per_chunk]
        np.testing.assert_array_equal(np.concatenate(audio), expected_audio)
        assert not model._active
        assert model._stream.synchronize.call_count == repetition + 1
    assert model.tokens.call_count == (1 if prevalidate or not repeat else 2)


@pytest.fixture
def cuda_session_factory(monkeypatch):
    session = Mock()
    session.get_providers.return_value = [runtime.CUDA_PROVIDER, runtime.CPU_PROVIDER]
    session.get_provider_options.return_value = {
        runtime.CUDA_PROVIDER: {
            "device_id": "0", "use_tf32": "0", "enable_cuda_graph": "1", "has_user_compute_stream": "1",
        },
    }
    session.get_provider_graph_assignment_info.return_value = [
        SimpleNamespace(ep_name=runtime.CUDA_PROVIDER, get_nodes=lambda: [SimpleNamespace(op_type="MatMul")]),
    ]
    create = Mock(return_value=session)
    monkeypatch.setattr(runtime.ort, "InferenceSession", create)
    return create, session


@pytest.fixture
def engine_setup(monkeypatch, bundle):
    """Exercise constructor wiring without opening CUDA sessions."""
    meta = json.loads((bundle / "bundle.json").read_text())
    meta.update(
        flow_lm_state_manifest=[dict(key="k", shape=[1, 16, 0, 64],
                                     input_name="state_0", output_name="out_state_0")],
        mimi_state_manifest=[],
    )
    (bundle / "bundle.json").write_text(json.dumps(meta))
    transformed = bundle.parent / "optimized"
    transformed.mkdir()
    for path in ("flow_lm_main.onnx", "flow_lm_flow.onnx"):
        (transformed / path).touch()

    calls = Mock()
    sessions = tuple(Mock() for _ in range(4))
    calls.transform.return_value = transformed
    calls.create_session.side_effect = sessions
    monkeypatch.setattr(runtime, "prepare_optimized_models", calls.transform)
    monkeypatch.setattr(runtime, "_CudaStream", calls.create_stream)
    monkeypatch.setattr(runtime, "_cuda_session", calls.create_session)
    monkeypatch.setattr(runtime, "BoundSession", calls.bound_session)
    monkeypatch.setattr(runtime, "_gpu_value", calls.gpu_value)
    monkeypatch.setattr(runtime, "CudaLatentBuffer", calls.latent_buffer)
    monkeypatch.setattr(runtime, "Tokenizer", SimpleNamespace(from_file=Mock()))
    monkeypatch.setattr(runtime.ort, "OrtValue", SimpleNamespace(ortvalue_from_numpy=Mock()))
    monkeypatch.setattr(runtime.CudaGraphPocketONNX, "_check_contracts", calls.check_contracts)
    monkeypatch.setattr(runtime.PocketONNX, "__init__",
                        Mock(side_effect=AssertionError("Upstream inference engine constructed")))

    stream = calls.create_stream.return_value
    expected_sessions = [
        call(bundle / "text_conditioner.onnx", stream, 2, profile_dir=None),
        call(transformed / "flow_lm_main.onnx", stream, 2, graph=True, profile_dir=None),
        call(transformed / "flow_lm_flow.onnx", stream, 2, graph=True, profile_dir=None),
        call(bundle / "mimi_decoder.onnx", stream, 2, allow_mimi_shape_ops=True, profile_dir=None),
    ]
    return SimpleNamespace(calls=calls, sessions=sessions, stream=stream, expected_sessions=expected_sessions)


def test_engine_constructs_exactly_four_fp32_sessions(bundle, engine_setup):
    setup = engine_setup
    engine = runtime.CudaGraphPocketONNX(bundle)
    try:
        setup.calls.transform.assert_called_once_with(bundle, revision=MODEL_REVISION)
        assert setup.calls.create_session.call_args_list == setup.expected_sessions
        assert (engine.text_cond, engine.main, engine.flow, engine.dec) == setup.sessions
        assert setup.calls.bound_session.call_args_list == [
            call(engine.text_cond, "token_ids", "text_embeddings"),
            call(engine.dec, "latent", "audio", manifest=engine.meta["mimi_state_manifest"]),
        ]
        setup.calls.check_contracts.assert_called_once_with()
        setup.calls.latent_buffer.assert_called_once_with(3, engine.ldim)
    finally:
        engine.close()
    setup.stream.close.assert_called_once_with()


def test_missing_fp32_graph_has_no_int8_fallback_and_releases_partial_engine(bundle, engine_setup):
    setup = engine_setup
    missing = bundle / "mimi_decoder.onnx"
    missing.unlink()
    (bundle / "mimi_decoder_int8.onnx").touch()
    loaded = iter(setup.sessions)

    def create_session(path, *args, **kwargs):
        if not path.is_file():
            raise NoSuchFile(str(path))
        return next(loaded)

    setup.calls.create_session.side_effect = create_session
    engine = runtime.CudaGraphPocketONNX.__new__(runtime.CudaGraphPocketONNX)

    def close():
        assert engine.text_cond is None and engine.main is None and engine.flow is None
        assert not engine._buckets and not engine.voices

    setup.stream.close.side_effect = close
    with pytest.raises(NoSuchFile) as exc:
        engine.__init__(bundle)
    assert str(missing) in str(exc.value)
    assert setup.calls.create_session.call_args_list == setup.expected_sessions
    setup.calls.bound_session.assert_not_called()
    setup.stream.synchronize.assert_called_once_with()
    setup.stream.close.assert_called_once_with()
    assert engine._closed


def test_failed_cuda_stream_preflight_creates_no_sessions(bundle, engine_setup):
    calls = engine_setup.calls
    failure = RuntimeError("CUDA preflight failed")
    calls.create_stream.side_effect = failure
    with pytest.raises(RuntimeError) as exc:
        runtime.CudaGraphPocketONNX(bundle)
    assert exc.value is failure
    calls.create_session.assert_not_called()


@pytest.fixture
def contract_model(model):
    def session(inputs, outputs):
        def arg(name):
            dtype = "tensor(int64)" if name in {"position", "query_offsets", "out_position"} else "tensor(float)"
            return SimpleNamespace(name=name, type=dtype)

        def memory_infos(names):
            return [SimpleNamespace(name="Cuda", device_id=runtime.CUDA_DEVICE_ID) for _ in names]

        sess = Mock()
        sess.get_inputs.return_value = [arg(name) for name in inputs]
        sess.get_outputs.return_value = [arg(name) for name in outputs]
        sess.get_input_memory_infos.return_value = memory_infos(inputs)
        sess.get_output_memory_infos.return_value = memory_infos(outputs)
        return sess

    model._manifest = (dict(input_name="state_0", output_name="out_state_0"),)
    model.main = session(
        ("sequence", "text_embeddings", "position", "query_offsets", "state_0"),
        ("conditioning", "eos_logit", "out_position", "out_state_0"),
    )
    model.flow = session(("c", "x"), ("latent",))
    model.dec = session(("latent",), ("audio",))
    model._decoder = SimpleNamespace(input_devices={"latent": "cuda"})
    model._check_contracts()
    return model


@pytest.mark.parametrize("session,method,index,attr,bad,match", [
    ("main", "get_inputs", 4, "name", "wrong_state", "Unexpected static CUDA graph inputs"),
    ("flow", "get_outputs", 0, "name", "flow_dir", "Unexpected static CUDA graph outputs"),
    ("main", "get_inputs", 2, "type", "tensor(float)", "Unexpected static CUDA graph dtype"),
    ("flow", "get_inputs", 1, "type", "tensor(float16)", "Unexpected static CUDA graph dtype"),
    ("main", "get_input_memory_infos", 0, "name", "Cpu", "Static CUDA graph I/O must stay on CUDA"),
    ("flow", "get_output_memory_infos", 0, "device_id", 1, "Static CUDA graph I/O must stay on CUDA"),
    ("dec", "get_output_memory_infos", 0, "name", "Cpu", "Mimi must produce audio on CUDA"),
])
def test_graph_session_contract_rejects_invalid_io(contract_model, session, method, index, attr, bad, match):
    sess = getattr(contract_model, session)
    setattr(getattr(sess, method).return_value[index], attr, bad)
    with pytest.raises(RuntimeError, match=match):
        contract_model._check_contracts()


def test_mimi_input_latent_must_remain_on_cuda(contract_model):
    contract_model._decoder.input_devices["latent"] = "cpu"
    with pytest.raises(RuntimeError, match="Mimi's latent input must stay on CUDA"):
        contract_model._check_contracts()


def test_strict_sessions_request_cuda_graph_and_disable_cpu_fallback(cuda_session_factory):
    create, session = cuda_session_factory
    stream = SimpleNamespace(address=123)
    assert runtime._cuda_session(Path("main.onnx"), stream, 2, graph=True) is session
    args, kwargs = create.call_args
    assert args[0] == "main.onnx"
    assert args[1].get_session_config_entry("session.disable_cpu_ep_fallback") == "1"
    assert args[1].get_session_config_entry("session.record_ep_graph_assignment_info") == "1"
    assert kwargs["providers"] == [(runtime.CUDA_PROVIDER, {
        "device_id": 0, "use_tf32": 0, "enable_cuda_graph": 1, "user_compute_stream": 123,
    })]
    assert kwargs["enable_fallback"] is False


def test_unexpected_cpu_compute_is_not_a_fallback(cuda_session_factory):
    _, session = cuda_session_factory
    stream = SimpleNamespace(address=123)
    session.get_provider_graph_assignment_info.return_value.append(
        SimpleNamespace(ep_name=runtime.CPU_PROVIDER, get_nodes=lambda: [SimpleNamespace(name="CPU", op_type="MatMul")])
    )
    with pytest.raises(RuntimeError, match="unexpected CPUExecutionProvider"):
        runtime._cuda_session(Path("main.onnx"), stream, 2, graph=True)
    session.get_provider_options.return_value[runtime.CUDA_PROVIDER]["enable_cuda_graph"] = "0"
    with pytest.raises(RuntimeError, match="unexpected CPU compute nodes"):
        runtime._cuda_session(Path("mimi_decoder.onnx"), stream, 2, allow_mimi_shape_ops=True)


@pytest.mark.parametrize("name,value", [
    ("use_tf32", "1"),
    ("device_id", "2"),
    ("enable_cuda_graph", "0"),
], ids=["tf32", "device", "graph-disabled"])
def test_cuda_option_mismatch_rejected(cuda_session_factory, name, value):
    _, session = cuda_session_factory
    session.get_provider_options.return_value[runtime.CUDA_PROVIDER][name] = value
    with pytest.raises(RuntimeError, match=f"unexpected CUDA option {name}"):
        runtime._cuda_session(Path("main.onnx"), SimpleNamespace(address=123), 2, graph=True)


def test_missing_cuda_options_rejected(cuda_session_factory):
    _, session = cuda_session_factory
    session.get_provider_options.return_value = {runtime.CPU_PROVIDER: {}}
    with pytest.raises(RuntimeError, match="unexpected CUDA option device_id"):
        runtime._cuda_session(Path("main.onnx"), SimpleNamespace(address=123), 2, graph=True)


@pytest.mark.parametrize("value", [None, "0"], ids=["missing", "disabled"])
def test_missing_shared_compute_stream_rejected(cuda_session_factory, value):
    _, session = cuda_session_factory
    options = session.get_provider_options.return_value[runtime.CUDA_PROVIDER]
    if value is None:
        options.pop("has_user_compute_stream")
    else:
        options["has_user_compute_stream"] = value
    with pytest.raises(RuntimeError, match="expected the shared CUDA stream"):
        runtime._cuda_session(Path("main.onnx"), SimpleNamespace(address=123), 2, graph=True)


@pytest.mark.parametrize("providers", [
    [runtime.CPU_PROVIDER],
    [runtime.CPU_PROVIDER, runtime.CUDA_PROVIDER],
], ids=["cpu-only", "cpu-first"])
def test_session_rejects_non_cuda_primary_provider(cuda_session_factory, providers):
    _, session = cuda_session_factory
    session.get_providers.return_value = providers
    with pytest.raises(RuntimeError, match="CUDA EP is not active"):
        runtime._cuda_session(Path("main.onnx"), SimpleNamespace(address=123), 2, graph=True)


def test_session_rejects_registered_but_unused_cuda(cuda_session_factory):
    _, session = cuda_session_factory
    session.get_provider_graph_assignment_info.return_value[0].get_nodes = lambda: []
    with pytest.raises(RuntimeError, match="no model operators assigned to CUDA"):
        runtime._cuda_session(Path("main.onnx"), SimpleNamespace(address=123), 2, graph=True)


def test_cuda_initialization_failure_is_not_retried(cuda_session_factory):
    create, _ = cuda_session_factory
    failure = RuntimeError("CUDA out of memory")
    create.side_effect = failure
    with pytest.raises(RuntimeError) as exc:
        runtime._cuda_session(Path("main.onnx"), SimpleNamespace(address=123), 2, graph=True)
    assert exc.value is failure
    assert create.call_count == 1
    assert not create.call_args.kwargs["enable_fallback"]


def test_mimi_cpu_allowlist_excludes_attention_tensor_math(cuda_session_factory):
    create, session = cuda_session_factory
    stream = SimpleNamespace(address=123)
    session.get_provider_options.return_value[runtime.CUDA_PROVIDER]["enable_cuda_graph"] = "0"
    cpu_shape_nodes = [
        SimpleNamespace(name="/decoder_transformer/transformer/layers.0/self_attn/Add_4", op_type="Add"),
        SimpleNamespace(name="Gather_token_4", op_type="Gather"),
    ]
    session.get_provider_graph_assignment_info.return_value.append(
        SimpleNamespace(ep_name=runtime.CPU_PROVIDER, get_nodes=lambda: cpu_shape_nodes)
    )
    assert runtime._cuda_session(Path("mimi_decoder.onnx"), stream, 2, allow_mimi_shape_ops=True) is session
    assert create.call_args.kwargs["providers"] == [(runtime.CUDA_PROVIDER, {
        "device_id": 0, "use_tf32": 0, "enable_cuda_graph": 0, "user_compute_stream": 123,
    }), runtime.CPU_PROVIDER]
    assert create.call_args.kwargs["enable_fallback"] is False
    # Same op type and model subgraph, but a neural tensor Add, not shape math.
    cpu_shape_nodes.append(
        SimpleNamespace(name="/decoder_transformer/transformer/layers.0/self_attn/Add_6", op_type="Add")
    )
    with pytest.raises(RuntimeError, match="unexpected CPU compute nodes"):
        runtime._cuda_session(Path("mimi_decoder.onnx"), stream, 2, allow_mimi_shape_ops=True)
