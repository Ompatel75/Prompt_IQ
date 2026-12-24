"""Unit tests for TokenCounter (tiktoken cl100k_base)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_LOGIC_DIR = str(Path(__file__).resolve().parent.parent)
if _LOGIC_DIR not in sys.path:
    sys.path.insert(0, _LOGIC_DIR)

from prompt_compressor.token_counter import DEFAULT_ENCODING, TokenCounter


def test_token_counter_metadata_labels_approximate() -> None:
    counter = TokenCounter()
    assert counter.encoding_name == DEFAULT_ENCODING
    assert counter.is_approximate is True
    assert "approximate" in counter.method_label.lower()
    assert "cl100k_base" in counter.method_label


def test_token_counter_empty_and_normal_text() -> None:
    counter = TokenCounter()
    assert counter.count("") == 0
    assert counter.count_words("") == 0
    assert counter.count_chars("") == 0

    sample = "Hello world! This is a token counting test."
    tokens = counter.count(sample)
    assert tokens > 0
    assert counter.count_words(sample) == 8
    assert counter.count_chars(sample) == len(sample)


def test_token_counter_handles_literal_special_token_text() -> None:
    counter = TokenCounter()
    # Must not raise ValueError on literal special-token sequences.
    assert counter.count("Literal <|endoftext|> marker inside a prompt.") > 0


def test_token_counter_invalid_type_raises() -> None:
    counter = TokenCounter()
    with pytest.raises(TypeError, match="str"):
        counter.count(12345)  # type: ignore[arg-type]
