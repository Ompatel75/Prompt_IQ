"""Unit tests for the Prompt Compression Engine."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PACKAGE_PARENT = str(Path(__file__).resolve().parent.parent.parent)
if _PACKAGE_PARENT not in sys.path:
    sys.path.insert(0, _PACKAGE_PARENT)

from prompt_compressor.compressor import PromptCompressor


@pytest.fixture(scope="module")
def compressor() -> PromptCompressor:
    """Shared PromptCompressor fixture (model is cached as a singleton)."""
    return PromptCompressor()


def _assert_valid_stats(result: dict) -> None:
    """Verify internal consistency of compression statistics."""
    expected_keys = {
        "original_text",
        "compressed_text",
        "original_tokens",
        "compressed_tokens",
        "compression_ratio",
        "target_compression_ratio",
        "reduction_percentage",
        "processing_time_seconds",
    }
    assert expected_keys.issubset(result.keys())
    assert result["processing_time_seconds"] >= 0.0
    assert result["compressed_tokens"] <= result["original_tokens"]

    if result["original_tokens"] == 0:
        assert result["compressed_tokens"] == 0
        assert result["compression_ratio"] == 0.0
        assert result["reduction_percentage"] == 0.0
    else:
        expected_ratio = round(
            result["compressed_tokens"] / result["original_tokens"], 4
        )
        expected_reduction = round(
            (1.0 - result["compressed_tokens"] / result["original_tokens"]) * 100.0,
            2,
        )
        assert result["compression_ratio"] == pytest.approx(expected_ratio, abs=1e-4)
        assert result["reduction_percentage"] == pytest.approx(
            expected_reduction, abs=1e-2
        )


def test_short_paragraph(compressor: PromptCompressor) -> None:
    text = (
        "Machine learning models process large amounts of data to identify "
        "patterns and make accurate predictions on unseen examples."
    )
    result = compressor.compress(text=text, compression_ratio=0.5)
    _assert_valid_stats(result)
    assert result["compressed_tokens"] < result["original_tokens"]
    assert isinstance(result["compressed_text"], str)
    assert len(result["compressed_text"].strip()) > 0


def test_long_paragraph(compressor: PromptCompressor) -> None:
    text = (
        "Modern cloud-native architectures rely on loosely coupled microservices "
        "communicating over well-defined APIs and asynchronous message queues. "
        "When traffic surges unexpectedly, horizontal autoscaling provisions "
        "additional compute replicas while load balancers distribute incoming "
        "requests across healthy instances. However, database connection pools, "
        "cache invalidation storms, and cascading retries can still overwhelm "
        "downstream dependencies unless engineers configure strict timeouts, "
        "bulkhead isolation, rate limiting, and graceful degradation strategies. "
    ) * 4

    result = compressor.compress(text=text, compression_ratio=0.5)
    _assert_valid_stats(result)
    assert result["compressed_tokens"] <= result["original_tokens"]
    assert result["compressed_tokens"] < result["original_tokens"]
    assert len(result["compressed_text"].strip()) > 0


def test_repeated_information(compressor: PromptCompressor) -> None:
    text = (
        "Please remember to save the configuration file before restarting. "
        "Please remember to save the configuration file before restarting. "
        "Please remember to save the configuration file before restarting. "
        "Also verify the TLS certificate expiration date."
    )
    result = compressor.compress(text=text, compression_ratio=0.5)
    _assert_valid_stats(result)
    assert result["compressed_tokens"] < result["original_tokens"]
    assert "TLS" in result["compressed_text"] or "certificate" in result["compressed_text"]


def test_technical_programming_prompt(compressor: PromptCompressor) -> None:
    text = (
        "Refactor the Python FastAPI endpoint to use SQLAlchemy async sessions "
        "with PostgreSQL connection pooling, Pydantic v2 validation schemas, "
        "and Redis caching for idempotency keys."
    )
    result = compressor.compress(text=text, compression_ratio=0.5)
    _assert_valid_stats(result)
    assert result["compressed_tokens"] < result["original_tokens"]
    assert len(result["compressed_text"].strip()) > 0


@pytest.mark.parametrize("ratio", [0.3, 0.5, 0.7])
def test_compression_ratios(compressor: PromptCompressor, ratio: float) -> None:
    text = (
        "In natural language processing, token-level prompt compression removes "
        "redundant or highly predictable tokens while keeping informative context "
        "intact so downstream language models can still answer accurately."
    )
    result = compressor.compress(text=text, compression_ratio=ratio)
    _assert_valid_stats(result)
    assert result["target_compression_ratio"] == ratio
    assert result["compressed_tokens"] <= result["original_tokens"]
    # Compressed token count should roughly track the requested ratio.
    assert result["compressed_tokens"] <= round(result["original_tokens"] * ratio) + 2


def test_ratio_ordering_monotonicity(compressor: PromptCompressor) -> None:
    text = (
        "Distributed consensus algorithms such as Raft and Paxos ensure state "
        "machine replication across unreliable networks by electing a leader, "
        "appending log entries, and committing changes once a quorum acknowledges."
    )
    res_30 = compressor.compress(text=text, compression_ratio=0.3)
    res_50 = compressor.compress(text=text, compression_ratio=0.5)
    res_70 = compressor.compress(text=text, compression_ratio=0.7)

    assert res_30["compressed_tokens"] <= res_50["compressed_tokens"]
    assert res_50["compressed_tokens"] <= res_70["compressed_tokens"]


def test_empty_input(compressor: PromptCompressor) -> None:
    for empty in ("", "   \n\t  "):
        result = compressor.compress(text=empty, compression_ratio=0.5)
        _assert_valid_stats(result)
        assert result["original_tokens"] == 0
        assert result["compressed_tokens"] == 0
        assert result["compressed_text"] == ""


def test_very_short_input(compressor: PromptCompressor) -> None:
    result_one = compressor.compress(text="Hello", compression_ratio=0.5)
    _assert_valid_stats(result_one)
    assert result_one["original_tokens"] == 1
    assert result_one["compressed_tokens"] == 1
    assert result_one["compressed_text"] == "Hello"

    result_two = compressor.compress(text="Hello world", compression_ratio=0.5)
    _assert_valid_stats(result_two)
    assert result_two["compressed_tokens"] <= result_two["original_tokens"]
    assert len(result_two["compressed_text"]) > 0


def test_original_token_order_preserved(compressor: PromptCompressor) -> None:
    text = "Alpha beta gamma delta epsilon zeta eta theta iota kappa."
    tokenization = compressor.tokenizer.tokenize(text)
    scored = compressor.scorer.score(tokenization)
    selected = compressor.selector.select(scored, compression_ratio=0.5)

    selected_indices = [tok.index for tok in selected]
    assert selected_indices == sorted(selected_indices)
    assert len(selected_indices) == len(set(selected_indices))


def test_invalid_inputs_raise_clear_errors(compressor: PromptCompressor) -> None:
    with pytest.raises(ValueError, match="compression_ratio"):
        compressor.compress(text="Some prompt", compression_ratio=0.0)

    with pytest.raises(ValueError, match="compression_ratio"):
        compressor.compress(text="Some prompt", compression_ratio=-0.2)

    with pytest.raises(ValueError, match="compression_ratio"):
        compressor.compress(text="Some prompt", compression_ratio=1.5)

    with pytest.raises(TypeError, match="compression_ratio"):
        compressor.compress(text="Some prompt", compression_ratio=True)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="text"):
        compressor.compress(text=12345, compression_ratio=0.5)  # type: ignore[arg-type]


def test_model_singleton_cache() -> None:
    first = PromptCompressor()
    second = PromptCompressor()
    assert first.model_manager.model is second.model_manager.model
