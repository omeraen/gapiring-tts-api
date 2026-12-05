from __future__ import annotations

import os
from dataclasses import dataclass, field

MODEL_ID = "gapiring-large-v2"
MODEL_REPO = "islomov/gapi-uz-gapiring-v2"
MODEL_REVISION = "71708521a1abf11c7c7f207c38b91a5235c0e35f"
MODEL_VARIANT = "large"
MODEL_PRECISION = "full"
SAMPLE_WIDTH = 2
DEFAULT_TEMPERATURE = 0.3  # bundle.json at the pinned revision
MAX_FRAGMENT_CHARS = 200


@dataclass(frozen=True)
class Settings:
    api_key: str = field(repr=False)
    max_input_chars: int

    def __post_init__(self) -> None:
        if (
            not self.api_key
            or not self.api_key.isascii()
            or any(not char.isprintable() or char.isspace() for char in self.api_key)
        ):
            raise ValueError("TTS_API_KEY must be a non-empty ASCII token without whitespace")
        if self.max_input_chars <= 0:
            raise ValueError("MAX_INPUT_CHARS must be a positive integer")

    @classmethod
    def from_env(cls) -> Settings:
        try:
            max_input_chars = int(os.environ["MAX_INPUT_CHARS"])
        except (KeyError, ValueError) as exc:
            raise ValueError("MAX_INPUT_CHARS must be set to a positive integer") from exc
        return cls(
            api_key=os.environ.get("TTS_API_KEY", ""),
            max_input_chars=max_input_chars,
        )

