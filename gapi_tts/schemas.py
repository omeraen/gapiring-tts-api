from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from gapiring.engine import ROLE_MANNERS, tags_for

from .config import MODEL_ID

Voice = Literal["f1", "m1"]
Role = Literal["operator", "assistant", "assistant_formal", "narrator", "emotional"]
Normalization = Literal["literary", "conversational"]
AudioFormat = Literal["pcm", "wav"]
NonNegativeFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class SpeechRequest(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "model": MODEL_ID,
                    "input": "Assalomu alaykum!",
                    "voice": "f1",
                    "role": "assistant",
                    "manner": "warm",
                    "pause": 0.25,
                    "normalize": "literary",
                    "response_format": "pcm",
                }
            ]
        },
    )

    model: Literal["gapiring-large-v2"] = MODEL_ID
    input: str = Field(min_length=1, description="Text before normalization.")
    voice: Voice
    role: Role
    manner: str = Field(min_length=1, description="Allowed manners depend on the role; see /v1/voices.")
    pause: NonNegativeFloat = Field(le=10, description="Silence between fragments, in seconds.")
    serious: bool = False
    hesitant: bool = False
    normalize: Normalization | None = Field(description="Required; null disables text normalization.")
    seed: int = Field(default=0, ge=0)
    temperature: NonNegativeFloat | SkipJsonSchema[None] = Field(
        default_factory=lambda: None,
        description="Defaults to the model configuration when omitted; see /v1/voices.",
    )
    response_format: AudioFormat

    @field_validator("temperature")
    @classmethod
    def validate_temperature(cls, value: float | None) -> float:
        if value is None:
            raise ValueError("temperature must be a number when provided")
        return value

    @model_validator(mode="after")
    def validate_style(self) -> "SpeechRequest":
        if self.manner not in ROLE_MANNERS[self.role]:
            raise ValueError(f"manner for {self.role!r} must be one of {ROLE_MANNERS[self.role]}")
        # Use the original library to validate combinations of modifiers and styles.
        tags_for(self.role, self.manner, serious=self.serious, hesitant=self.hesitant)
        return self

