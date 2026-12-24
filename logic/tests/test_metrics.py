"""Unit tests for CompressionMetrics and reporting helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_LOGIC_DIR = str(Path(__file__).resolve().parent.parent)
if _LOGIC_DIR not in sys.path:
    sys.path.insert(0, _LOGIC_DIR)

from prompt_compressor.metrics import compute_metrics, format_metrics_report
from prompt_compressor.token_counter import TokenCounter


def test_metrics_calculations_consistent() -> None:
    counter = TokenCounter()
    original = (
        "This is a fairly detailed prompt containing repeated background context "
        "that should compress into a noticeably shorter version for the LLM."
    )
    compressed = "Detailed prompt that should compress shorter for LLM."

    m = compute_metrics(
        original_text=original,
        compressed_text=compressed,
        token_counter=counter,
        execution_time_seconds=0.12345,
        target_rate=0.5,
    )

    orig_tok = counter.count(original)
    comp_tok = counter.count(compressed)

    assert m.original_chars == len(original)
    assert m.compressed_chars == len(compressed)
    assert m.original_words == len(original.split())
    assert m.compressed_words == len(compressed.split())
    assert m.original_tokens == orig_tok
    assert m.compressed_tokens == comp_tok
    assert m.tokens_saved == orig_tok - comp_tok
    assert m.token_reduction_pct == pytest.approx(
        round(((orig_tok - comp_tok) / orig_tok) * 100.0, 2), abs=1e-2
    )
    assert m.compression_ratio == pytest.approx(round(orig_tok / comp_tok, 4), abs=1e-4)
    assert m.retention_ratio == pytest.approx(round(comp_tok / orig_tok, 4), abs=1e-4)
    assert m.execution_time_seconds == 0.1235
    assert m.target_rate == 0.5
    assert "approximate" in m.token_count_method.lower()


def test_metrics_handles_zero_and_empty_safely() -> None:
    counter = TokenCounter()
    m_empty = compute_metrics("", "", counter, 0.0, 0.5)
    assert m_empty.original_tokens == 0
    assert m_empty.compressed_tokens == 0
    assert m_empty.tokens_saved == 0
    assert m_empty.token_reduction_pct == 0.0
    assert m_empty.compression_ratio == 0.0
    assert m_empty.retention_ratio == 0.0

    m_zero_comp = compute_metrics("Some non-empty prompt.", "", counter, 0.01, 0.3)
    assert m_zero_comp.compression_ratio == 0.0
    assert m_zero_comp.token_reduction_pct == 100.0


def test_format_metrics_report_contains_key_fields() -> None:
    counter = TokenCounter()
    m = compute_metrics("Hello world example prompt.", "Hello world.", counter, 0.25, 0.5)
    report = format_metrics_report(m)
    assert "tiktoken:cl100k_base" in report
    assert "Token reduction" in report
    assert "Compression ratio" in report
    assert "Execution time" in report
