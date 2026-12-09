"""Real integration via HTTP and the OpenAI SDK, not a hosted OpenAI API."""

import io
import os
import wave

import httpx2
import numpy as np
import pytest
from gapiring import SAMPLE_RATE
from openai import AuthenticationError, BadRequestError, OpenAI

from gapi_tts.config import MODEL_ID
from gapi_tts.text import prepare_fragments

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
    response = httpx2.get(base_url.removesuffix("/v1") + "/health", headers=headers)
    response.raise_for_status()
    assert response.json()["ready"] is True
    response = httpx2.get(base_url + "/voices", headers=headers)
    response.raise_for_status()
    assert response.json()["model"] == MODEL_ID


@pytest.mark.parametrize(
    ("voice", "role", "manner", "modifier", "seed", "temperature"),
    [
        ("f1", "assistant", "warm", {}, 42, 0.3),
        ("m1", "narrator", "news", {"serious": True}, 17, 0.0),
    ],
)
def test_real_pcm_and_wav(sdk, voice, role, manner, modifier, seed, temperature):
    params = {
        "model": MODEL_ID,
        "input": "Assalomu alaykum! Sizga qanday yordam bera olaman?",
        "voice": voice,
        "extra_body": {
            "role": role,
            "manner": manner,
            "pause": 0.25,
            "normalize": "literary",
            "seed": seed,
            "temperature": temperature,
            **modifier,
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
    with OpenAI(base_url=str(sdk.base_url), api_key="wrong-local-key", max_retries=0) as bad_client:
        with pytest.raises(AuthenticationError):
            bad_client.audio.speech.create(**params)


def test_real_multifragment_pause_and_wav(sdk):
    text = ("Bugun kutubxonamizga yangi kitoblar keldi. Ularni o'qishingiz mumkin. " * 4).strip()
    fragments = prepare_fragments(text, None, 4096)
    assert len(fragments) > 1
    pause = 0.1375
    params = {
        "model": MODEL_ID, "voice": "m1", "response_format": "wav",
        "extra_body": {"role": "narrator", "manner": "book", "normalize": None,
                       "pause": pause, "temperature": 0.0, "seed": 11},
    }

    def pcm(part):
        response = sdk.audio.speech.create(**params, input=part)
        with wave.open(io.BytesIO(response.content), "rb") as result:
            assert (result.getframerate(), result.getnchannels(), result.getsampwidth()) == (SAMPLE_RATE, 1, 2)
            return result.readframes(result.getnframes())

    combined = pcm(text)
    expected = (b"\0" * (2 * int(SAMPLE_RATE * pause))).join(pcm(fragment) for fragment in fragments)
    assert combined == expected


def test_disconnect_does_not_block_next_synthesis(sdk):
    params = {
        "model": MODEL_ID,
        "input": ("Assalomu alaykum! Sizga qanday yordam bera olaman? " * 20).strip(),
        "voice": "m1",
        "extra_body": {
            "role": "assistant",
            "manner": "calm",
            "pause": 0.0,
            "normalize": "conversational",
            "hesitant": True,
        },
    }
    independent = {
        "model": MODEL_ID,
        "input": "Assalomu alaykum, bu ovoz sinovi.",
        "voice": "f1",
        "extra_body": {
            "role": "assistant", "manner": "warm", "pause": 0.25,
            "normalize": None, "seed": 42, "temperature": 0.3,
        },
    }

    def independent_pcm():
        with sdk.audio.speech.with_streaming_response.create(**independent, response_format="pcm") as response:
            return b"".join(response.iter_bytes())

    before = independent_pcm()
    assert before and any(before)
    with sdk.audio.speech.with_streaming_response.create(**params, response_format="pcm") as response:
        assert next(response.iter_bytes())
        # Health remains responsive while the inference thread is occupied.
        base_url = str(sdk.base_url).rstrip("/").removesuffix("/v1")
        health = httpx2.get(base_url + "/health", headers={"Authorization": f"Bearer {sdk.api_key}"}, timeout=5.0)
        health.raise_for_status()
        # Drop the response before exhausting the native generator.
    assert independent_pcm() == before
    wav = sdk.audio.speech.create(**independent, response_format="wav")
    with wave.open(io.BytesIO(wav.content), "rb") as result:
        assert result.readframes(result.getnframes()) == before
