"""Compression statistics calculation and readable reporting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict

from prompt_compressor.token_counter import TokenCounter


@dataclass(frozen=True)
class CompressionMetrics:
    """
    Metrics captured for every compression operation.

    Formulas:
        token_reduction_pct = ((original_tokens - compressed_tokens) / original_tokens) * 100
        compression_ratio   = original_tokens / compressed_tokens
        retention_ratio     = compressed_tokens / original_tokens
    """

    original_chars: int
    compressed_chars: int
    original_words: int
    compressed_words: int
    original_tokens: int
    compressed_tokens: int
    tokens_saved: int
    token_reduction_pct: float
    compression_ratio: float
    retention_ratio: float
    execution_time_seconds: float
    target_rate: float
    token_count_method: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize metrics to a plain dictionary."""
        return asdict(self)


def compute_metrics(
    original_text: str,
    compressed_text: str,
    token_counter: TokenCounter,
    execution_time_seconds: float,
    target_rate: float,
) -> CompressionMetrics:
    """
    Calculate compression statistics using a single shared TokenCounter.

    Handles empty prompts and zero-token denominators safely without raising
    ZeroDivisionError.
    """
    original_chars = token_counter.count_chars(original_text)
    compressed_chars = token_counter.count_chars(compressed_text)
    original_words = token_counter.count_words(original_text)
    compressed_words = token_counter.count_words(compressed_text)
    original_tokens = token_counter.count(original_text)
    compressed_tokens = token_counter.count(compressed_text)

    tokens_saved = original_tokens - compressed_tokens

    if original_tokens > 0:
        token_reduction_pct = ((original_tokens - compressed_tokens) / original_tokens) * 100.0
        retention_ratio = compressed_tokens / original_tokens
    else:
        token_reduction_pct = 0.0
        retention_ratio = 0.0

    if compressed_tokens > 0:
        compression_ratio = original_tokens / compressed_tokens
    else:
        compression_ratio = 0.0

    return CompressionMetrics(
        original_chars=original_chars,
        compressed_chars=compressed_chars,
        original_words=original_words,
        compressed_words=compressed_words,
        original_tokens=original_tokens,
        compressed_tokens=compressed_tokens,
        tokens_saved=tokens_saved,
        token_reduction_pct=round(token_reduction_pct, 2),
        compression_ratio=round(compression_ratio, 4),
        retention_ratio=round(retention_ratio, 4),
        execution_time_seconds=round(max(0.0, execution_time_seconds), 4),
        target_rate=target_rate,
        token_count_method=token_counter.method_label,
    )


def format_metrics_report(metrics: CompressionMetrics) -> str:
    """Render CompressionMetrics as a readable text table for CLI output."""
    lines = [
        "Compression Statistics",
        "----------------------",
        f"Token counter        : {metrics.token_count_method}",
        f"Target retention rate: {metrics.target_rate}",
        f"Characters           : {metrics.original_chars} -> {metrics.compressed_chars}",
        f"Words                : {metrics.original_words} -> {metrics.compressed_words}",
        f"Tokens (approx.)     : {metrics.original_tokens} -> {metrics.compressed_tokens}",
        f"Tokens saved         : {metrics.tokens_saved}",
        f"Token reduction      : {metrics.token_reduction_pct:.2f}%",
        f"Compression ratio    : {metrics.compression_ratio:.2f}x (original / compressed)",
        f"Actual retention     : {metrics.retention_ratio:.4f} (compressed / original)",
        f"Execution time       : {metrics.execution_time_seconds:.4f}s",
    ]
    return "\n".join(lines)
