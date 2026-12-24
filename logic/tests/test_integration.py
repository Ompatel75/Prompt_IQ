"""Optional integration test that downloads and runs the real LLMLingua-2 model.

Skipped by default during normal unit tests so CI and quick checks stay fast.
Enable with:
    $env:RUN_LLMLINGUA_INTEGRATION = "1"
    pytest logic/tests/test_integration.py -v
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

_LOGIC_DIR = str(Path(__file__).resolve().parent.parent)
if _LOGIC_DIR not in sys.path:
    sys.path.insert(0, _LOGIC_DIR)

from prompt_compressor.engine import PromptCompressionEngine
from prompt_compressor.model_loader import DEFAULT_MODEL_NAME

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LLMLINGUA_INTEGRATION") != "1",
    reason="Set RUN_LLMLINGUA_INTEGRATION=1 to run the real LLMLingua-2 model test.",
)


def test_real_llmlingua2_compression() -> None:
    engine = PromptCompressionEngine(model_name=DEFAULT_MODEL_NAME, device="auto")
    prompt = (
        "You are an experienced backend engineer reviewing a Python microservice that "
        "handles 1250 requests per second with a p99 latency SLA of 180 ms. "
        "Please carefully inspect the database connection pool configuration, explain "
        "why blocking I/O inside an async event loop degrades latency, and suggest "
        "prioritized steps to stabilize performance using retries with exponential backoff "
        "and circuit breakers. Refer to https://docs.example.com/runbooks/latency-spikes."
    )
    result = engine.compress(prompt, rate=0.5, preserve_urls=True)
    assert result.skipped_compression is False
    assert result.metrics.compressed_tokens < result.metrics.original_tokens
    assert "https://docs.example.com/runbooks/latency-spikes" in result.compressed_prompt
