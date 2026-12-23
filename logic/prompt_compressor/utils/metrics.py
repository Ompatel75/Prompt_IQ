"""Compression statistics and metrics helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class CompressionMetrics:
    """Structured compression result and statistics."""

    original_text: str
    compressed_text: str
    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    target_compression_ratio: float
    reduction_percentage: float
    processing_time_seconds: float
    mode: str = "llmlingua"
    protected_token_count: int = 0
    iterations_run: int = 1
    algorithm_details: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to a plain dictionary."""
        return asdict(self)


def compute_compression_metrics(
    original_text: str,
    compressed_text: str,
    original_tokens: int,
    compressed_tokens: int,
    target_compression_ratio: float,
    processing_time_seconds: float,
    mode: str = "llmlingua",
    protected_token_count: int = 0,
    iterations_run: int = 1,
    algorithm_details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Compute internally consistent compression statistics.

    Returns a dictionary matching the PromptCompressor.compress() contract.
    """
    if original_tokens > 0:
        achieved_ratio = compressed_tokens / original_tokens
        reduction_pct = (1.0 - achieved_ratio) * 100.0
    else:
        achieved_ratio = 0.0
        reduction_pct = 0.0

    metrics = CompressionMetrics(
        original_text=original_text,
        compressed_text=compressed_text,
        original_tokens=original_tokens,
        compressed_tokens=compressed_tokens,
        compression_ratio=round(achieved_ratio, 4),
        target_compression_ratio=target_compression_ratio,
        reduction_percentage=round(reduction_pct, 2),
        processing_time_seconds=round(processing_time_seconds, 4),
        mode=mode,
        protected_token_count=protected_token_count,
        iterations_run=iterations_run,
        algorithm_details=algorithm_details,
    )
    return metrics.to_dict()
