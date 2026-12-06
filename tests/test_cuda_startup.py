from types import SimpleNamespace
from unittest.mock import Mock, call

import gapiring
import pytest

import gapi_tts.synthesis as synthesis
from gapi_tts.config import MODEL_PRECISION, MODEL_REPO, MODEL_REVISION, MODEL_VARIANT


REQUIRED_VOICE_FILES = tuple(f"voices/{voice}.npy" for voice in gapiring.VOICES)


@pytest.fixture
def startup(monkeypatch, bundle):
    engine = SimpleNamespace(meta={"temperature": 0.3})
    calls = Mock()
    calls.require_cuda.return_value = None
    calls.fetch.return_value = bundle.parent
    calls.create_engine.return_value = engine
    monkeypatch.setattr(gapiring, "REPO", MODEL_REPO)
    monkeypatch.setattr(synthesis, "require_cuda", calls.require_cuda)
    monkeypatch.setattr(gapiring, "fetch", calls.fetch)
    monkeypatch.setattr(synthesis, "PocketONNX", calls.create_engine)
    return SimpleNamespace(calls=calls, bundle=bundle, engine=engine)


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
    ]
    assert synthesizer._engine is startup.engine
    assert synthesizer.default_temperature == 0.3


def test_load_rejects_repository_override(monkeypatch, startup):
    monkeypatch.setattr(gapiring, "REPO", "other/model")
    with pytest.raises(RuntimeError, match="Only the original model repository"):
        synthesis.Synthesizer.load()
    assert not startup.calls.mock_calls


@pytest.mark.parametrize("missing", REQUIRED_VOICE_FILES)
def test_load_requires_voice_files(startup, missing):
    (startup.bundle / missing).unlink()
    with pytest.raises(RuntimeError, match="Incomplete Gapiring FP32 bundle") as exc:
        synthesis.Synthesizer.load()
    assert missing in str(exc.value)
    startup.calls.create_engine.assert_not_called()
