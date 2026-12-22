"""Unit tests for the Prompt Compression Engine."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PACKAGE_PARENT = str(Path(__file__).resolve().parent.parent.parent)
if _PACKAGE_PARENT not in sys.path:
    sys.path.insert(0, _PACKAGE_PARENT)

from prompt_compressor.compression.sentence_budget import (
    SentenceBudgetAllocator,
    split_into_sentences,
)
from prompt_compressor.compressor import PromptCompressor
from prompt_compressor.scoring.token_protection import (
    detect_filler_tokens,
    detect_protected_tokens,
)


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
        "mode",
        "protected_token_count",
        "iterations_run",
    }
    assert expected_keys.issubset(result.keys())
    assert result["processing_time_seconds"] >= 0.0
    assert result["compressed_tokens"] <= result["original_tokens"]
    assert result["mode"] in {"sentence_aware", "flat"}
    assert result["protected_token_count"] >= 0
    assert result["iterations_run"] >= 1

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


def test_protected_tokens_survive_aggressive_compression(
    compressor: PromptCompressor,
) -> None:
    text = (
        "Do not basically delete user_id or calculateTotal before 2026-12-22 "
        "because TLS latency is really 50% slower at 250ms, however never skip "
        "the check inside `run_guard` unless it doesn't matter."
    )
    result = compressor.compress(text=text, compression_ratio=0.3)
    _assert_valid_stats(result)
    assert result["protected_token_count"] > 0

    compressed = result["compressed_text"]
    for must_keep in ("not", "never", "user_id", "calculateTotal", "2026-12-22", "because", "TLS", "50%", "250ms", "however", "run_guard", "unless"):
        assert must_keep in compressed, f"Expected protected token '{must_keep}' in: {compressed}"

    # Filler words should be dropped when budget is tight.
    assert "basically" not in compressed.lower()
    assert "really" not in compressed.lower()


def test_filler_and_protected_detection_alignment(
    compressor: PromptCompressor,
) -> None:
    text = "Actually it is very, quite simple: do not drop item_count."
    tok = compressor.tokenizer.tokenize(text)
    pieces = [compressor.tokenizer.decode_single_token(tid) for tid in tok.token_ids]

    protected_mask = detect_protected_tokens(pieces)
    filler_mask = detect_filler_tokens(pieces)

    assert len(protected_mask) == len(pieces)
    assert len(filler_mask) == len(pieces)

    protected_joined = "".join(p for p, flag in zip(pieces, protected_mask) if flag)
    filler_joined = "".join(p for p, flag in zip(pieces, filler_mask) if flag).lower()

    assert "not" in protected_joined
    assert "item_count" in protected_joined
    assert "actually" in filler_joined
    assert "very" in filler_joined
    assert "quite" in filler_joined


def test_sentence_aware_vs_flat_mode(compressor: PromptCompressor) -> None:
    text = (
        "Please remember to save the file before exiting. "
        "Please remember to save the file before exiting. "
        "Please remember to save the file before exiting. "
        "Do not disable TLS certificate verification on port 8443 because auth_service depends on it."
    )
    sa_result = compressor.compress(
        text=text, compression_ratio=0.5, mode="sentence_aware"
    )
    flat_result = compressor.compress(
        text=text, compression_ratio=0.5, mode="flat"
    )

    _assert_valid_stats(sa_result)
    _assert_valid_stats(flat_result)
    assert sa_result["mode"] == "sentence_aware"
    assert flat_result["mode"] == "flat"
    assert sa_result["iterations_run"] == 1
    assert flat_result["iterations_run"] == 1
    assert sa_result["compressed_text"] != flat_result["compressed_text"]

    # Check sentence budget allocator directly: repeated sentence gets tighter ratio
    # than the high-information sentence, and budgets sum to the global target.
    tok = compressor.tokenizer.tokenize(text)
    scored = compressor.scorer.score(tok)
    sentences = split_into_sentences(scored)
    assert len(sentences) == 4

    allocator = SentenceBudgetAllocator()
    spans = allocator.allocate(scored, compression_ratio=0.5)
    assert sum(span.allocated_budget for span in spans) == round(len(scored) * 0.5)
    assert spans[2].allocated_ratio < spans[3].allocated_ratio


def test_windowed_scoring_toggle(compressor: PromptCompressor) -> None:
    text = (
        "Distributed systems balance throughput, tail latency, and fault tolerance "
        "across multiple availability zones during traffic spikes."
    )
    tok = compressor.tokenizer.tokenize(text)
    raw_scores = compressor.scorer.score(tok, use_windowed_scoring=False)
    win_scores = compressor.scorer.score(tok, use_windowed_scoring=True, window_size=3)

    assert len(raw_scores) == len(win_scores)
    # Raw surprisal field is preserved regardless of toggle.
    for r_tok, w_tok in zip(raw_scores, win_scores):
        assert r_tok.surprisal == pytest.approx(w_tok.surprisal, abs=1e-6)

    # At least one token's importance score should differ after smoothing.
    assert any(
        abs(r_tok.importance_score - w_tok.importance_score) > 1e-6
        for r_tok, w_tok in zip(raw_scores, win_scores)
    )

    res_raw = compressor.compress(
        text=text, compression_ratio=0.5, use_windowed_scoring=False
    )
    res_win = compressor.compress(
        text=text, compression_ratio=0.5, use_windowed_scoring=True, window_size=3
    )
    _assert_valid_stats(res_raw)
    _assert_valid_stats(res_win)

    selected_win = compressor.selector.select(win_scores, compression_ratio=0.5)
    indices = [t.index for t in selected_win]
    assert indices == sorted(indices)


def test_iterative_compression_converges_and_bounds_iterations(
    compressor: PromptCompressor,
) -> None:
    text = (
        "Modern web applications rely on layered caching, asynchronous task queues, "
        "connection pooling, structured logging, distributed tracing, and automated "
        "circuit breaking to stay responsive under unpredictable load spikes across "
        "regional deployments and third-party service integrations."
    )
    max_iters = 3
    result = compressor.compress(
        text=text,
        compression_ratio=0.5,
        iterative=True,
        max_iterations=max_iters,
    )
    _assert_valid_stats(result)
    assert 1 <= result["iterations_run"] <= max_iters
    assert result["compressed_tokens"] < result["original_tokens"]
    assert result["compressed_tokens"] <= round(result["original_tokens"] * 0.5) + 2

    # When protected tokens prevent reaching an ultra-low target, iterative mode
    # must stop cleanly instead of looping forever.
    protected_heavy = "Do not drop user_id, order_id, task_id, session_id, 100ms, 200ms, 50%."
    res_protected = compressor.compress(
        text=protected_heavy,
        compression_ratio=0.1,
        iterative=True,
        max_iterations=3,
    )
    _assert_valid_stats(res_protected)
    assert 1 <= res_protected["iterations_run"] <= 3


def test_invalid_new_parameters_raise_clear_errors(
    compressor: PromptCompressor,
) -> None:
    with pytest.raises(ValueError, match="mode"):
        compressor.compress(text="Hello world", compression_ratio=0.5, mode="unknown")

    with pytest.raises(ValueError, match="max_iterations"):
        compressor.compress(
            text="Hello world", compression_ratio=0.5, iterative=True, max_iterations=0
        )

    tok = compressor.tokenizer.tokenize("Hello world")
    with pytest.raises(ValueError, match="window_size"):
        compressor.scorer.score(tok, window_size=0)
