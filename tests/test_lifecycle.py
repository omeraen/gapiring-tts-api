import asyncio

import pytest

from gapi_tts.config import Settings
from gapi_tts.main import PCMStreamingResponse
from gapi_tts.schemas import SpeechRequest


@pytest.mark.parametrize("key", ["", " ", "a b", "a\n"])
def test_api_key_must_be_nonempty_token(key):
    with pytest.raises(ValueError, match="TTS_API_KEY"):
        Settings(api_key=key, max_input_chars=4096)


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
