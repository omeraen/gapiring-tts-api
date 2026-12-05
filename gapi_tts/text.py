from __future__ import annotations

import re

from gapiring.text_front import prepare

from .config import MAX_FRAGMENT_CHARS
from .schemas import Normalization

# Include trailing quotation/bracket marks in the fragment they belong to.
_SENTENCE_END = re.compile(r"""[.!?…]+["'’”»)\]]*(?=\s)|(?=\n)""")
_CLAUSE_END = re.compile(r"""[,;:—–]+["'’”»)\]]*(?=\s)""")
_WHITESPACE = re.compile(r"\s+")
# For text with no spaces between sentences/clauses, allow explicit
# punctuation boundaries as a fallback. Do not split decimal numbers.
_TIGHT_SENTENCE_END = re.compile(r"""[.!?…]+["'’”»)\]]*(?=[^\W\d_])""")
_TIGHT_CLAUSE_END = re.compile(r"""[,;:—–]+["'’”»)\]]*(?=[^\W\d_])""")


def _last_punctuation(window: str, patterns: tuple[re.Pattern[str], ...]) -> int:
    for pattern in patterns:
        cut = max(
            (m.end() for m in pattern.finditer(window) if 0 < m.end() <= MAX_FRAGMENT_CHARS),
            default=0,
        )
        if cut:
            return cut
    return 0


def split_text(text: str) -> tuple[str, ...]:
    """Cut at sentence ends, clause ends, or whole-word boundaries.

    Gapiring's own splitter has a softer limit; this is the API's hard
    200-character limit, applied to all roles after normalization.
    """
    remaining = text.strip()
    pieces: list[str] = []
    while len(remaining) > MAX_FRAGMENT_CHARS:
        # The extra character lets a boundary at exactly the limit match
        # real whitespace rather than an artificial end of the slice.
        window = remaining[: MAX_FRAGMENT_CHARS + 1]
        cut = _last_punctuation(window, (_SENTENCE_END, _CLAUSE_END))
        if not cut:
            cut = max(
                (m.start() for m in _WHITESPACE.finditer(window) if 0 < m.start() <= MAX_FRAGMENT_CHARS),
                default=0,
            )
        if not cut:
            cut = _last_punctuation(window, (_TIGHT_SENTENCE_END, _TIGHT_CLAUSE_END))
        if not cut:
            # Splitting a single overlong word would violate the whole-word
            # requirement. Reject it instead of truncating or mangling it.
            raise ValueError(f"A word exceeds the {MAX_FRAGMENT_CHARS}-character fragment limit")
        pieces.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    if remaining:
        pieces.append(remaining)
    return tuple(pieces)


def prepare_fragments(text: str, normalize: Normalization | None, max_input_chars: int) -> tuple[str, ...]:
    if len(text) > max_input_chars:
        raise ValueError(f"input exceeds MAX_INPUT_CHARS ({max_input_chars})")
    if not text.strip():
        raise ValueError("input must not be blank")
    normalized = prepare(text, register=normalize) if normalize is not None else text
    pieces = split_text(normalized)
    if not pieces:
        raise ValueError("input is empty after normalization")
    return pieces

