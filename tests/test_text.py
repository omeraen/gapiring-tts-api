import pytest
from gapiring.text_front import prepare

from gapi_tts.config import MAX_FRAGMENT_CHARS
from gapi_tts.text import prepare_fragments, split_text


def test_short_text_is_one_fragment():
    assert split_text("  Assalomu alaykum!  ") == ("Assalomu alaykum!",)


def test_prefers_sentence_then_clause_before_word_boundary():
    sentence = "Birinchi gap."
    clause = "Keyingi gapning birinchi qismi,"
    long_tail = " ".join(["salom"] * 70)
    pieces = split_text(f"{sentence} {clause} {long_tail}")
    assert pieces[:2] == (sentence, clause)
    assert " ".join(pieces) == f"{sentence} {clause} {long_tail}"


@pytest.mark.parametrize(
    "text",
    [
        " ".join(["salom"] * 150),
        " ".join(["O'zbekiston", "o‘rik", "[laugh]", "[pause]", "[breath]", "[sigh]"] * 50),
        "a" * 200 + " b",
        "a" * 199 + "!" + " b",
        "bir" + " " * 201 + "ikki",
        ("“Xush kelibsiz!”\n" * 25).strip(),
        " ".join(["Salom,", "yaxshimisiz?", "rahmat!"] * 50),
    ],
)
def test_no_fragment_exceeds_hard_limit_and_no_word_loss(text):
    pieces = split_text(text)
    assert pieces
    assert all(0 < len(piece) <= MAX_FRAGMENT_CHARS for piece in pieces)
    assert " ".join(pieces).split() == text.split()


def test_splits_normalized_text_not_source_text():
    source = ("Narxi 1 250 000 so'm. " * 8).strip()
    normalized = prepare(source, register="literary")
    pieces = prepare_fragments(source, "literary", 4096)
    assert len(source) < 200 < len(normalized)
    assert len(pieces) > 1
    assert " ".join(pieces).split() == normalized.split()
    assert all(len(piece) <= 200 for piece in pieces)


@pytest.mark.parametrize("mode", ["literary", "conversational"])
def test_uses_gapiring_normalization(mode):
    text = "Салом! Narxi 25 000 so‘m, Google Pay orqali. [sigh]"
    assert prepare_fragments(text, mode, 4096) == (prepare(text, register=mode),)


def test_null_does_not_normalize():
    text = "Салом! 25 000 so‘m, [laugh]"
    assert prepare_fragments(text, None, 4096) == (text,)


def test_raw_length_checked_before_normalization():
    with pytest.raises(ValueError, match="MAX_INPUT_CHARS"):
        prepare_fragments("  salom  ", "literary", 5)


@pytest.mark.parametrize("text", ["", " \n ", "😀"])
def test_rejects_empty_or_normalized_away_text(text):
    with pytest.raises(ValueError):
        prepare_fragments(text, "literary", 4096)


def test_rejects_indivisible_overlong_word():
    with pytest.raises(ValueError, match="word exceeds"):
        split_text("Salom. " + "a" * 201)


@pytest.mark.parametrize("separator", [".", "!", "?", ";", ",", "—"])
def test_explicit_punctuation_without_spaces(separator):
    text = ("a" * 149 + separator + "b" * 149 + separator + "c" * 149)
    pieces = split_text(text)
    assert "".join(pieces) == text
    assert all(len(piece) <= MAX_FRAGMENT_CHARS for piece in pieces)


def test_does_not_split_decimal_number_without_spaces():
    with pytest.raises(ValueError, match="word exceeds"):
        split_text("1" * 130 + "." + "2" * 130)

