import asyncio
import threading

import pytest
from fastapi.testclient import TestClient

from gapi_tts.config import Settings
from gapi_tts.main import InferenceWorker, PCMStreamingResponse, create_app
from gapi_tts.schemas import SpeechRequest


@pytest.mark.parametrize("key", ["", "a b", "a\n"])
def test_api_key_must_be_nonempty_token(key):
    with pytest.raises(ValueError, match="TTS_API_KEY"):
        Settings(api_key=key, max_input_chars=4096)


@pytest.mark.parametrize("value", [None, "invalid", "0"])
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
        worker = InferenceWorker()
        response = PCMStreamingResponse(synthesizer.stream_pcm(plan), lock, worker)
        assert not engine.calls

        async def send(message):
            if message["type"] == "http.response.body":
                assert message["more_body"] is True
                assert message["body"]
                raise OSError("client disconnected")

        try:
            with pytest.raises(OSError):
                await response.stream_response(send)
            assert not lock.locked()
            assert engine.closed == 1
        finally:
            await worker.close()

    asyncio.run(run())


def test_two_streams_never_enter_engine_concurrently(synthesizer, engine, payload):
    plan = synthesizer.prepare(SpeechRequest.model_validate(payload), 4096)

    async def run():
        lock = asyncio.Lock()
        worker = InferenceWorker()
        seen = []

        def sender(identifier):
            async def send(message):
                if message["type"] == "http.response.body" and message["body"]:
                    seen.append(identifier)
                    await asyncio.sleep(0.001)

            return send

        try:
            first = PCMStreamingResponse(synthesizer.stream_pcm(plan), lock, worker)
            second = PCMStreamingResponse(synthesizer.stream_pcm(plan), lock, worker)
            await asyncio.gather(first.stream_response(sender(1)), second.stream_response(sender(2)))
            assert seen in ([1, 1, 2, 2], [2, 2, 1, 1])
            assert engine.closed == 2
            assert not lock.locked()
        finally:
            await worker.close()

    asyncio.run(run())


def test_cancellation_during_native_step_waits_for_owner_thread_cleanup():
    async def run():
        lock = asyncio.Lock()
        worker = InferenceWorker()
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()
        events = []
        event_loop_thread = threading.get_ident()

        def chunks():
            events.append(("step", threading.get_ident()))
            loop.call_soon_threadsafe(started.set)
            try:
                assert release.wait(timeout=5)
                yield b"pcm"
            finally:
                events.append(("close", threading.get_ident()))

        async def send(_message):
            pass

        try:
            owner = await worker.run(threading.get_ident)
            assert owner != event_loop_thread
            response = PCMStreamingResponse(chunks(), lock, worker)
            task = asyncio.create_task(response.stream_response(send))
            await asyncio.wait_for(started.wait(), timeout=5)
            task.cancel()
            await asyncio.sleep(0)
            assert lock.locked()
            assert not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not lock.locked()
            assert events == [("step", owner), ("close", owner)]
            assert await worker.run(threading.get_ident) == owner
        finally:
            release.set()
            await worker.close()

    asyncio.run(run())


def test_model_load_pcm_wav_and_close_use_same_thread(synthesizer, engine, monkeypatch, payload, auth):
    events = []
    original = engine.stream

    def stream(*args, **kwargs):
        events.append(("stream", threading.get_ident()))
        try:
            yield from original(*args, **kwargs)
        finally:
            events.append(("stream closed", threading.get_ident()))

    def load():
        events.append(("load", threading.get_ident()))
        return synthesizer

    monkeypatch.setattr(engine, "stream", stream)
    monkeypatch.setattr(engine, "close", lambda: events.append(("close", threading.get_ident())))
    app = create_app(Settings(api_key="test-local-key", max_input_chars=4096), load_synthesizer=load)
    with TestClient(app) as client:
        assert client.post("/v1/audio/speech", headers=auth, json=payload).status_code == 200
        payload["response_format"] = "wav"
        assert client.post("/v1/audio/speech", headers=auth, json=payload).status_code == 200
    assert [event for event, _ in events] == [
        "load", "stream", "stream closed", "stream", "stream closed", "close",
    ]
    assert len({thread for _, thread in events}) == 1
    assert events[0][1] != threading.get_ident()
