"""Tests for the vocabulary table."""

import json
from pathlib import Path

import pytest

from src.loader import LoadError
from src.vocab import Vocabulary, build_byte_decoder, token_to_text

DECODER = build_byte_decoder()


def test_byte_decoder_covers_every_byte() -> None:
    """The table is a one-to-one map over the 256 byte values."""
    assert sorted(DECODER.values()) == list(range(256))


@pytest.mark.parametrize(
    ("token", "text"),
    [
        ("Ġsum", " sum"),
        ("Ċ", "\n"),
        ('":', '":'),
        ("Ã©", "é"),
        ("123", "123"),
    ],
    ids=["space", "newline", "json-punct", "two-byte-char", "digits"],
)
def test_token_to_text(token: str, text: str) -> None:
    """Known byte characters are turned back into real text."""
    assert token_to_text(token, DECODER) == text


@pytest.mark.parametrize(
    "token",
    ["Ã", "€", ""],
    ids=["partial-utf8", "unknown-char", "empty"],
)
def test_unusable_tokens_give_none(token: str) -> None:
    """Tokens without standalone text are marked as unusable."""
    assert token_to_text(token, DECODER) is None


def test_vocabulary_from_file(tmp_path: Path) -> None:
    """Missing ids and extra logit slots are filled with None."""
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps({"a": 0, "Ġb": 2}), encoding="utf-8")
    vocab = Vocabulary.from_file(path, size=4)
    assert vocab.size == 4
    assert vocab.texts == ("a", None, " b", None)
    assert vocab.text(2) == " b"
    assert vocab.text(99) is None


@pytest.mark.parametrize(
    ("content", "message"),
    [("[]", "expected a JSON object"), ('{"a": "0"}', "invalid id")],
    ids=["not-object", "string-id"],
)
def test_bad_vocab_file(tmp_path: Path, content: str, message: str) -> None:
    """A malformed vocab file is a LoadError, not a crash."""
    path = tmp_path / "vocab.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(LoadError, match=message):
        Vocabulary.from_file(path, size=4)
