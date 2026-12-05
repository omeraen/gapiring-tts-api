import asyncio

import pytest

from gapi_tts.config import MODEL_REVISION, Settings
from gapi_tts.main import PCMStreamingResponse
from gapi_tts.schemas import SpeechRequest
from gapi_tts.synthesis import Synthesizer


@pytest.mark.parametrize("key", ["", " ", "a b", "a\n"])
def test_api_key_must_be_nonempty_token(key):
    with pytest.raises(ValueError, match="TTS_API_KEY"):
        Settings(api_key=key, max_input_chars=4096)


@pytest.mark.parametrize("limit", [0, -1])
def test_max_input_chars_must_be_positive(limit):
    with pytest.raises(ValueError, match="MAX_INPUT_CHARS"):
        Settings(api_key="local", max_input_chars=limit)


@pytest.mark.parametrize("value", [None, "", "invalid", "0", "-1"])
def test_max_input_chars_required_from_env(monkeypatch, value):
    monkeypatch.setenv("TTS_API_KEY", "local")
    if value is None:
        monkeypatch.delenv("MAX_INPUT_CHARS", raising=False)
    else:
        monkeypatch.setenv("MAX_INPUT_CHARS", value)
    with pytest.raises(ValueError, match="MAX_INPUT_CHARS"):
        Settings.from_env()


def test_max_input_chars_loaded_from_env(monkeypatch):
    monkeypatch.setenv("TTS_API_KEY", "local")
    monkeypatch.setenv("MAX_INPUT_CHARS", "1234")
    assert Settings.from_env().max_input_chars == 1234


def test_load_uses_pinned_fp32_bundle(tmp_path, monkeypatch, engine):
    bundle = tmp_path / "large"
    (bundle / "voices").mkdir(parents=True)
    files = [
        "text_conditioner.onnx", "flow_lm_main.onnx", "flow_lm_flow.onnx",
        "mimi_decoder.onnx", "bundle.json", "tokenizer.json", "voices/f1.npy", "voices/m1.npy"
    ]
    for file in files:
        (bundle / file).touch()
    calls = []

    def fetch(model, **kwargs):
        calls.append((model, kwargs))
        return tmp_path

    def pocket(bundle_path, **kwargs):
        calls.append((bundle_path, kwargs))
        return engine

    monkeypatch.setattr("gapiring.fetch", fetch)
    monkeypatch.setattr("gapi_tts.synthesis.PocketONNX", pocket)
    loaded = Synthesizer.load()
    assert loaded.default_temperature == 0.3
    assert calls == [
        ("large", {"precision": "full", "revision": MODEL_REVISION}),
        (bundle, {"suffix": "", "normalize": None}),
    ]
    (bundle / "flow_lm_main.onnx").unlink()
    (bundle / "flow_lm_main_int8.onnx").touch()
    with pytest.raises(RuntimeError, match="Incomplete Gapiring FP32 bundle"):
        Synthesizer.load()


def test_pcm_is_lazy_and_closes_native_stream_on_disconnect(synthesizer, engine, payload):
    plan = synthesizer.prepare(SpeechRequest.model_validate(payload), 4096)

    async def run():
        lock = asyncio.Lock()
        response = PCMStreamingResponse(synthesizer.stream_pcm(plan), lock)
        assert not engine.calls

        async def send(message):
            if message["type"] == "http.response.body":
                assert message["more_body"] is True
                assert message["body"]
                raise OSError("client disconnected")

        with pytest.raises(OSError):
            await response.stream_response(send)
        assert not lock.locked()
        assert engine.closed == 1

    asyncio.run(run())


def test_two_streams_never_enter_engine_concurrently(synthesizer, engine, payload):
    plan = synthesizer.prepare(SpeechRequest.model_validate(payload), 4096)

    async def run():
        lock = asyncio.Lock()
        seen = []

        def sender(identifier):
            async def send(message):
                if message["type"] == "http.response.body" and message["body"]:
                    seen.append(identifier)
                    await asyncio.sleep(0.001)

            return send

        first = PCMStreamingResponse(synthesizer.stream_pcm(plan), lock)
        second = PCMStreamingResponse(synthesizer.stream_pcm(plan), lock)
        await asyncio.gather(first.stream_response(sender(1)), second.stream_response(sender(2)))
        assert seen in ([1, 1, 2, 2], [2, 2, 1, 1])
        assert engine.closed == 2
        assert not lock.locked()

    asyncio.run(run())
