import io
import json
import wave
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from gapiring import ROLES, SAMPLE_RATE, VOICES
from gapiring.engine import ROLE_MANNERS, tags_for
from gapiring.text_front import REGISTERS

from gapi_tts import synthesis
from gapi_tts.config import MODEL_ID, MODEL_REVISION, Settings
from gapi_tts.main import create_app
from gapi_tts.schemas import SpeechRequest
from gapi_tts.text import split_text


@pytest.mark.parametrize("endpoint,header", [
    ("/health", None),
    ("/v1/voices", None),
    ("/v1/audio/speech", None),
    ("/v1/audio/speech", "Bearer wrong-key"),
    ("/v1/audio/speech", "Basic test-local-key"),
    ("/v1/audio/speech", "Bearer"),
])
def test_required_authorization(client, payload, endpoint, header):
    headers = {} if header is None else {"Authorization": header}
    response = (
        client.post(endpoint, headers=headers, json=payload)
        if endpoint == "/v1/audio/speech"
        else client.get(endpoint, headers=headers)
    )
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json()["error"]["type"] == "authentication_error"


def test_authentication_precedes_json_parsing(client, auth):
    response = client.post("/v1/audio/speech", headers={"Content-Type": "application/json"}, content="{not-json")
    assert response.status_code == 401
    response = client.post(
        "/v1/audio/speech", headers={**auth, "Content-Type": "application/json"}, content="{not-json"
    )
    assert response.status_code == 400


def test_health_and_metadata(client, auth, engine):
    health = client.get("/health", headers=auth)
    assert health.status_code == 200
    assert health.json()["ready"] is True
    assert health.json()["precision"] == "fp32"
    assert health.json()["revision"] == MODEL_REVISION
    response = client.get("/v1/voices", headers=auth)
    assert response.status_code == 200
    data = response.json()
    fields = SpeechRequest.model_json_schema()["properties"]
    assert data["model"] == MODEL_ID
    assert data["voices"] == [{"id": "f1", "gender": "female"}, {"id": "m1", "gender": "male"}]
    assert data["roles"] == {role: list(manners) for role, manners in ROLE_MANNERS.items()}
    assert data["modifiers"]["serious"] == {"narrator": ["article", "news"]}
    assert data["modifiers"]["hesitant"]["assistant"] == [
        m for m in ROLE_MANNERS["assistant"] if m != "serious"
    ]
    assert set(data["sound_tags"]) == {"[laugh]", "[pause]", "[breath]", "[sigh]"}
    assert data["normalization"] == ["literary", "conversational", None]
    assert data["response_formats"] == fields["response_format"]["enum"]
    assert data["audio"] == {"sample_rate": 24_000, "channels": 1, "encoding": "pcm_s16le"}
    assert data["limits"]["max_input_chars"] == 4096
    assert data["limits"]["max_fragment_chars"] == 200
    assert data["limits"]["pause"] == {
        "minimum": fields["pause"]["minimum"], "maximum": fields["pause"]["maximum"], "unit": "seconds",
    }
    assert data["limits"]["seed"] == {"minimum": fields["seed"]["minimum"], "default": fields["seed"]["default"]}
    assert data["limits"]["temperature"] == {"minimum": fields["temperature"]["minimum"], "default": engine.meta["temperature"]}


def test_swagger_and_required_nullable_field(client):
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert schema["components"]["securitySchemes"]["TTS API key"] == {"type": "http", "scheme": "bearer"}
    assert schema["paths"]["/v1/audio/speech"]["post"]["security"]
    speech_schema = schema["components"]["schemas"]["SpeechRequest"]
    assert set(speech_schema["required"]) == {
        "input", "voice", "role", "manner", "pause", "normalize", "response_format"
    }
    assert speech_schema["properties"]["voice"]["enum"] == list(VOICES)
    assert speech_schema["properties"]["role"]["enum"] == list(ROLES)
    assert speech_schema["properties"]["response_format"]["enum"] == ["pcm", "wav"]
    assert speech_schema["properties"]["normalize"]["anyOf"] == [
        {"enum": list(REGISTERS), "type": "string"},
        {"type": "null"},
    ]
    temperature_schema = speech_schema["properties"]["temperature"]
    assert temperature_schema["type"] == "number"
    assert temperature_schema["minimum"] == 0
    assert "default" not in temperature_schema
    assert "maximum" not in temperature_schema
    assert speech_schema["properties"]["pause"]["minimum"] == 0
    assert speech_schema["properties"]["pause"]["maximum"] == 10
    responses = schema["paths"]["/v1/audio/speech"]["post"]["responses"]
    assert set(responses["200"]["content"]) == {"audio/pcm", "audio/wav"}
    assert "422" not in responses


def test_default_parameters_reach_native_engine(client, auth, payload, engine):
    response = client.post("/v1/audio/speech", headers=auth, json=payload)
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/pcm"
    assert "content-length" not in response.headers  # a StreamingResponse, not a buffered body
    assert len(response.content) == 12
    assert engine.calls == [{
        "text": "Assalomu alaykum!",
        "tags": tags_for("assistant", "warm"),
        "voice": "f1",
        "seed": 0,
        "temperature": None,
        "context": engine.contexts[0],
    }]
    assert engine.context_calls == [{
        "text": "Assalomu alaykum!",
        "tags": tags_for("assistant", "warm"),
        "voice": "f1",
    }]
    assert engine.closed == 1


@pytest.mark.parametrize(
    "role,manner,modifiers",
    [
        ("operator", "brisk", {}),
        ("narrator", "article", {"serious": True}),
        ("assistant", "dictation", {"hesitant": True}),
    ],
)
def test_style_and_parameters_forwarded(client, auth, payload, engine, role, manner, modifiers):
    payload.update(
        role=role, manner=manner, voice="m1", seed=123, temperature=0.0, normalize=None, **modifiers
    )
    response = client.post("/v1/audio/speech", headers=auth, json=payload)
    assert response.status_code == 200
    assert engine.calls[0]["tags"] == tags_for(role, manner, **modifiers)
    assert engine.calls[0]["seed"] == 123
    assert engine.calls[0]["temperature"] == 0.0
    assert engine.calls[0]["voice"] == "m1"


def test_fragment_limit_and_pause(client, auth, payload, engine):
    text = " ".join(["Salom"] * 90)
    payload.update(input=text, normalize=None, pause=10, seed=7, temperature=0.6)
    response = client.post("/v1/audio/speech", headers=auth, json=payload)
    assert response.status_code == 200
    pieces = split_text(text)
    assert len(pieces) > 1
    assert [call["text"] for call in engine.calls] == list(pieces)
    assert engine.context_calls == [
        dict(text=piece, tags=tags_for("assistant", "warm"), voice="f1")
        for piece in pieces
    ]
    assert all(call["context"] is context for call, context in zip(engine.calls, engine.contexts, strict=True))
    assert all(len(call["text"]) <= 200 for call in engine.calls)
    assert all(call["seed"] == 7 and call["temperature"] == 0.6 for call in engine.calls)
    clip = response.content[:12]
    gap = bytes(10 * SAMPLE_RATE * 2)
    assert response.content == gap.join([clip] * len(pieces))


def test_wav_contains_same_pcm_and_has_complete_header(client, auth, payload):
    payload.update(input=" ".join(["Salom"] * 80), normalize=None, pause=0.01)
    pcm = client.post("/v1/audio/speech", headers=auth, json=payload)
    payload["response_format"] = "wav"
    wav_response = client.post("/v1/audio/speech", headers=auth, json=payload)
    assert wav_response.status_code == 200
    assert wav_response.headers["content-type"] == "audio/wav"
    assert int(wav_response.headers["content-length"]) == len(wav_response.content)
    with wave.open(io.BytesIO(wav_response.content), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, SAMPLE_RATE)
        assert wav.readframes(wav.getnframes()) == pcm.content


def test_wav_inference_errors_are_server_errors(synthesizer, engine, auth, payload, monkeypatch):
    def fail_stream(*args, **kwargs):
        raise ValueError("Inference failed")

    monkeypatch.setattr(engine, "stream", fail_stream)
    app = create_app(Settings(api_key="test-local-key", max_input_chars=4096), load_synthesizer=lambda: synthesizer)
    payload["response_format"] = "wav"
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post("/v1/audio/speech", headers=auth, json=payload)
        assert response.status_code == 500
        assert not app.state.synthesis_lock.locked()


def test_missing_required_nullable_field_is_rejected(client, auth, payload, engine):
    del payload["normalize"]
    response = client.post("/v1/audio/speech", headers=auth, json=payload)
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "normalize"
    assert engine.calls == []


@pytest.mark.parametrize("response_format", ["pcm", "wav"])
def test_later_fragment_context_error_precedes_all_synthesis(client, auth, payload, engine, monkeypatch, response_format):
    payload.update(input=" ".join(["Salom"] * 90), normalize=None, response_format=response_format)
    visited = []
    original = engine.validate_context

    def validate(text, tags, voice):
        visited.append(text)
        if len(visited) == 2:
            raise ValueError("Required K/V context exceeds capacity")
        return original(text, tags, voice)

    monkeypatch.setattr(engine, "validate_context", validate)
    response = client.post("/v1/audio/speech", headers=auth, json=payload)
    assert response.status_code == 400
    assert "K/V context" in response.json()["error"]["message"]
    assert visited == list(split_text(payload["input"])[:2])
    assert not engine.calls

@pytest.mark.parametrize(
    "changes",
    [
        {"model": "other-model"},
        {"voice": "alloy"},
        {"role": "speaker"},
        {"manner": "news"},
        {"manner": ""},
        {"serious": True},
        {"role": "narrator", "manner": "book", "serious": True},
        {"role": "assistant_formal", "hesitant": True},
        {"manner": "serious", "hesitant": True},
        {"role": "narrator", "manner": "article", "serious": True, "hesitant": True},
        {"pause": -0.1},
        {"pause": 10.01},
        {"pause": "0.1"},
        {"pause": True},
        {"seed": -1},
        {"seed": 1.5},
        {"seed": True},
        {"temperature": -1},
        {"temperature": None},
        {"temperature": "0.3"},
        {"normalize": "other"},
        {"response_format": "mp3"},
        {"input": ""},
        {"input": "a" * 201, "normalize": None},
        {"speed": 2},
    ],
)
def test_invalid_requests_do_not_start_synthesis(client, auth, payload, engine, changes):
    payload.update(changes)
    response = client.post("/v1/audio/speech", headers=auth, json=payload)
    assert response.status_code == 400, response.text
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert engine.calls == []


@pytest.mark.parametrize("field", ["pause", "temperature"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numbers_are_rejected(client, auth, payload, engine, field, value):
    payload[field] = value
    response = client.post(
        "/v1/audio/speech",
        headers={**auth, "Content-Type": "application/json"},
        content=json.dumps(payload),
    )
    assert response.status_code == 400
    assert engine.calls == []


def test_configured_raw_limit_and_model_loaded_once(synthesizer, engine, payload, auth):
    calls = []

    def load():
        calls.append("loaded")
        return synthesizer

    app = create_app(Settings(api_key="test-local-key", max_input_chars=5), load_synthesizer=load)
    assert calls == []
    with TestClient(app) as client:
        assert calls == ["loaded"]
        payload.update(input="Salom", normalize=None)
        assert client.post("/v1/audio/speech", headers=auth, json=payload).status_code == 200
        payload["input"] = "Salom "
        assert client.post("/v1/audio/speech", headers=auth, json=payload).status_code == 400
        assert len(engine.calls) == 1
        assert client.get("/v1/voices", headers=auth).json()["limits"]["max_input_chars"] == 5
        assert calls == ["loaded"]
        app.state.synthesizer = None
        assert client.get("/health", headers=auth).status_code == 503
    assert engine.close_calls == 1


@pytest.mark.parametrize("pause,words", [(0, 160), (0.25, 160), (10, 160), (0.25, 1)],
                         ids=["zero", "normal", "maximum", "single-fragment"])
def test_stream_pauses_are_exact_and_allocated_once(synthesizer, payload, monkeypatch, pause, words):
    payload.update(input=" ".join(["Salom"] * words), normalize=None, pause=pause)
    plan = synthesizer.prepare(SpeechRequest.model_validate(payload), 4096)
    fragments = len(plan.fragments)
    assert (fragments == 1 if words == 1 else fragments > 2)
    allocate = Mock(wraps=synthesis.silence_pcm16)
    monkeypatch.setattr(synthesis, "silence_pcm16", allocate)

    chunks = synthesizer.stream_pcm(plan)
    first = next(chunks)
    allocate.assert_not_called()
    pcm = [first, *chunks]
    pause_samples = int(pause * SAMPLE_RATE)
    silence = bytes(pause_samples * 2)
    clip = b"".join(pcm[:2])
    assert len(clip) == 12
    assert b"".join(pcm) == silence.join([clip] * fragments)

    if pause_samples and fragments > 1:
        allocate.assert_called_once_with(pause_samples)
        gaps = [chunk for chunk in pcm if len(chunk) == len(silence)]
        assert len(gaps) == fragments - 1
        assert all(gap is gaps[0] for gap in gaps)
    else:
        allocate.assert_not_called()
