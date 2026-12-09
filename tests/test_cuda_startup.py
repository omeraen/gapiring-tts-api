from inspect import signature
from types import SimpleNamespace
from unittest.mock import Mock, call

import gapiring
import pytest

import gapi_tts.synthesis as synthesis
from gapi_tts.config import MODEL_PRECISION, MODEL_REPO, MODEL_REVISION, MODEL_VARIANT


@pytest.fixture
def startup(monkeypatch, bundle):
    completed = []

    def stream(text, tags, voice, **params):
        yield None
        yield None
        completed.append(voice)

    engine = SimpleNamespace(meta={"temperature": 0.3}, stream=Mock(side_effect=stream), close=Mock())
    calls = Mock()
    calls.require_cuda.return_value = None
    calls.fetch.return_value = bundle.parent
    calls.create_engine.return_value = engine
    calls.tags_for.return_value = "warmup-tags"
    monkeypatch.setattr(gapiring, "REPO", MODEL_REPO)
    monkeypatch.setattr(synthesis, "require_cuda", calls.require_cuda)
    monkeypatch.setattr(gapiring, "fetch", calls.fetch)
    monkeypatch.setattr(synthesis, "CudaGraphPocketONNX", calls.create_engine)
    monkeypatch.setattr(synthesis, "tags_for", calls.tags_for)
    return SimpleNamespace(calls=calls, bundle=bundle, engine=engine, completed=completed)


def test_load_stops_before_fetch_when_preflight_fails(startup):
    failure = RuntimeError("Preflight failed")
    startup.calls.require_cuda.side_effect = failure
    with pytest.raises(RuntimeError) as exc:
        synthesis.Synthesizer.load()
    assert exc.value is failure
    assert startup.calls.mock_calls == [call.require_cuda()]


def test_load_uses_pinned_fp32_model(startup):
    synthesizer = synthesis.Synthesizer.load()
    assert startup.calls.mock_calls == [
        call.require_cuda(),
        call.fetch(MODEL_VARIANT, precision=MODEL_PRECISION, revision=MODEL_REVISION),
        call.create_engine(startup.bundle),
        call.tags_for("assistant", "warm"),
    ]
    assert startup.engine.stream.call_args_list == [
        call("Assalomu alaykum, bu ovoz sinovi.", tags="warmup-tags",
             voice=voice, seed=42, temperature=0.3)
        for voice in gapiring.VOICES
    ]
    assert startup.completed == list(gapiring.VOICES)
    assert synthesizer._engine is startup.engine
    assert synthesizer.default_temperature == 0.3


def test_load_rejects_repository_override(monkeypatch, startup):
    monkeypatch.setattr(gapiring, "REPO", "other/model")
    with pytest.raises(RuntimeError, match="Only the original model repository"):
        synthesis.Synthesizer.load()
    assert not startup.calls.mock_calls


def test_load_requires_voice_files(startup):
    missing = "voices/m1.npy"
    (startup.bundle / missing).unlink()
    with pytest.raises(RuntimeError, match="Incomplete Gapiring FP32 bundle") as exc:
        synthesis.Synthesizer.load()
    assert missing in str(exc.value)
    startup.calls.create_engine.assert_not_called()


def test_close_releases_engine_once(startup):
    synthesizer = synthesis.Synthesizer.load()
    synthesizer.close()
    synthesizer.close()
    startup.engine.close.assert_called_once_with()
    assert synthesizer._engine is None


def test_graph_initialization_errors_do_not_fall_back(startup):
    failure = RuntimeError("Graph initialization failed")
    startup.calls.create_engine.side_effect = failure
    with pytest.raises(RuntimeError) as exc:
        synthesis.Synthesizer.load()
    assert exc.value is failure
    startup.calls.create_engine.assert_called_once_with(startup.bundle)
    startup.calls.tags_for.assert_not_called()
    startup.engine.stream.assert_not_called()


def test_warmup_failure_closes_engine(startup):
    engine = startup.engine
    events = []

    def fail(*args, **kwargs):
        try:
            yield None
            raise RuntimeError("Warmup synthesis failed")
        finally:
            events.append("stream closed")

    engine.stream.side_effect = fail
    engine.close.side_effect = lambda: events.append("engine closed")
    with pytest.raises(RuntimeError, match="Warmup synthesis failed"):
        synthesis.Synthesizer.load()
    engine.close.assert_called_once_with()
    assert engine.stream.call_count == 1
    assert events == ["stream closed", "engine closed"]


def test_load_accepts_no_backend_selector():
    assert not signature(synthesis.Synthesizer.load).parameters
