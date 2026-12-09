import json
from collections.abc import Generator
from pathlib import Path

import gapiring
import numpy as np
import pytest
from fastapi.testclient import TestClient

from gapi_tts.config import MODEL_VARIANT, Settings
from gapi_tts.cuda_runtime import ValidatedContext
from gapi_tts.main import create_app
from gapi_tts.synthesis import Synthesizer


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    bundle = tmp_path / MODEL_VARIANT
    (bundle / "voices").mkdir(parents=True)
    (bundle / "bundle.json").write_text(json.dumps({
        "latent_dim": 32, "conditioning_dim": 1024,
    }))
    for graph in ("text_conditioner", "flow_lm_main", "flow_lm_flow", "mimi_decoder"):
        (bundle / f"{graph}.onnx").touch()
    for voice in gapiring.VOICES:
        (bundle / "voices" / f"{voice}.npy").touch()
    return bundle


class FakeEngine:
    meta = {"temperature": 0.42}

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.context_calls: list[dict] = []
        self.contexts: list[ValidatedContext] = []
        self.closed = 0
        self.close_calls = 0

    def validate_context(self, text: str, tags: str, voice: str) -> ValidatedContext:
        self.context_calls.append(dict(text=text, tags=tags, voice=voice))
        context = ((len(self.context_calls),), 1, 67)
        self.contexts.append(context)
        return context

    def close(self) -> None:
        self.close_calls += 1

    def stream(self, text: str, **params) -> Generator[np.ndarray, None, None]:
        self.calls.append({"text": text, **params})
        try:
            yield np.array([-1.5, -0.5, 0, 0.5], dtype=np.float32)
            yield np.array([1, 1.5], dtype=np.float32)
        finally:
            self.closed += 1


@pytest.fixture
def engine() -> FakeEngine:
    return FakeEngine()


@pytest.fixture
def synthesizer(engine) -> Synthesizer:
    return Synthesizer(engine)


@pytest.fixture
def client(synthesizer):
    app = create_app(Settings(api_key="test-local-key", max_input_chars=4096), load_synthesizer=lambda: synthesizer)
    with TestClient(app) as client:
        yield client


@pytest.fixture
def auth() -> dict[str, str]:
    return {"Authorization": "Bearer test-local-key"}


@pytest.fixture
def payload() -> dict:
    return {
        "input": "Assalomu alaykum!",
        "voice": "f1",
        "role": "assistant",
        "manner": "warm",
        "pause": 0.25,
        "normalize": "literary",
        "response_format": "pcm",
    }
