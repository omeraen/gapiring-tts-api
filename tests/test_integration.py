"""Real integration via HTTP and the OpenAI SDK, not a hosted OpenAI API."""

import io
import os
import wave

import httpx
import numpy as np
import pytest
from gapiring import SAMPLE_RATE
from openai import AuthenticationError, BadRequestError, OpenAI

from gapi_tts.config import MODEL_ID, MODEL_REVISION

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def sdk():
    base_url = os.environ.get("TTS_TEST_BASE_URL")
    if not base_url:
        pytest.skip("Set TTS_TEST_BASE_URL to the running local service, e.g. http://127.0.0.1:8000/v1")
    with OpenAI(base_url=base_url, api_key=os.environ["TTS_API_KEY"], timeout=120.0, max_retries=0) as client:
        yield client


def test_real_health_and_metadata(sdk):
    base_url = str(sdk.base_url).rstrip("/")
    headers = {"Authorization": f"Bearer {sdk.api_key}"}
    response = httpx.get(base_url.removesuffix("/v1") + "/health", headers=headers)
    response.raise_for_status()
    assert response.json()["ready"] is True
    assert response.json()["revision"] == MODEL_REVISION
    assert response.json()["precision"] == "fp32"
    response = httpx.get(base_url + "/voices", headers=headers)
    response.raise_for_status()
    assert response.json()["model"] == MODEL_ID
    assert response.json()["audio"]["sample_rate"] == SAMPLE_RATE
    assert response.json()["limits"]["pause"] == {"minimum": 0, "maximum": 10, "unit": "seconds"}


def test_real_pcm_and_wav(sdk):
    params = {
        "model": MODEL_ID,
        "input": "Assalomu alaykum! Sizga qanday yordam bera olaman?",
        "voice": "f1",
        "extra_body": {
            "role": "assistant",
            "manner": "warm",
            "pause": 0.25,
            "normalize": "literary",
            "seed": 42,
            "temperature": 0.3,
        },
    }
    with sdk.audio.speech.with_streaming_response.create(**params, response_format="pcm") as response:
        assert response.headers["content-type"] == "audio/pcm"
        assert "content-length" not in response.headers
        chunks = list(response.iter_bytes())
    assert len(chunks) > 1
    pcm = b"".join(chunks)
    samples = np.frombuffer(pcm, dtype="<i2")
    assert samples.size > SAMPLE_RATE // 4
    assert np.any(samples != 0)

    wav = sdk.audio.speech.create(**params, response_format="wav")
    with wave.open(io.BytesIO(wav.content), "rb") as result:
        assert (result.getframerate(), result.getnchannels(), result.getsampwidth()) == (24_000, 1, 2)
        assert result.getnframes() > SAMPLE_RATE // 4
        assert result.readframes(result.getnframes()) == pcm


def test_sdk_gets_openai_compatible_errors(sdk):
    params = {
        "model": MODEL_ID,
        "input": "Salom!",
        "voice": "f1",
        "response_format": "pcm",
        "extra_body": {"role": "assistant", "manner": "warm", "pause": -1, "normalize": None},
    }
    with pytest.raises(BadRequestError):
        sdk.audio.speech.create(**params)
    params["extra_body"]["pause"] = 10.01
    with pytest.raises(BadRequestError):
        sdk.audio.speech.create(**params)
    with OpenAI(base_url=str(sdk.base_url), api_key="wrong-local-key", max_retries=0) as bad_client:
        with pytest.raises(AuthenticationError):
            bad_client.audio.speech.create(**params)


def test_disconnect_does_not_block_next_synthesis(sdk):
    params = {
        "model": MODEL_ID,
        "input": "Assalomu alaykum! Sizga qanday yordam bera olaman?",
        "voice": "m1",
        "extra_body": {
            "role": "assistant",
            "manner": "calm",
            "pause": 0.0,
            "normalize": "conversational",
            "hesitant": True,
        },
    }
    with sdk.audio.speech.with_streaming_response.create(**params, response_format="pcm") as response:
        assert next(response.iter_bytes())
        # Drop the response before exhausting the native generator.
    params["input"] = "Salom!"
    wav = sdk.audio.speech.create(**params, response_format="wav")
    with wave.open(io.BytesIO(wav.content), "rb") as result:
        assert result.getnframes() > 0


def test_real_inter_fragment_pause(sdk):
    # Force two fragments without requiring a long and expensive utterance.
    params = {
        "model": MODEL_ID,
        "input": "Salom!" + " " * 201 + "Yaxshimisiz?",
        "voice": "m1",
        "response_format": "pcm",
        "extra_body": {
            "role": "narrator",
            "manner": "article",
            "serious": True,
            "pause": 0,
            "normalize": None,
            "seed": 17,
        },
    }
    without_pause = sdk.audio.speech.create(**params).content
    params["extra_body"]["pause"] = 10
    with_pause = sdk.audio.speech.create(**params).content
    silence = bytes(SAMPLE_RATE * 10 * 2)
    assert len(with_pause) == len(without_pause) + len(silence)
    assert silence in with_pause
