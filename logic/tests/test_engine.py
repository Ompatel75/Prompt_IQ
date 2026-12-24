"""Unit tests for PromptCompressionEngine and LLMLinguaModelLoader (mocked, no downloads)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List
from unittest.mock import MagicMock

import pytest

_LOGIC_DIR = str(Path(__file__).resolve().parent.parent)
if _LOGIC_DIR not in sys.path:
    sys.path.insert(0, _LOGIC_DIR)

from prompt_compressor.cli import main as cli_main
from prompt_compressor.engine import PromptCompressionEngine
from prompt_compressor.model_loader import (
    DEFAULT_MODEL_NAME,
    CudaOOMError,
    LLMLinguaModelLoader,
    ModelLoadError,
    resolve_device,
)


class _FakeLLMLinguaCompressor:
    """Deterministic mock matching llmlingua.PromptCompressor.compress_prompt()."""

    def __init__(self) -> None:
        self.calls: List[dict[str, Any]] = []

    def compress_prompt(
        self,
        prompt: str,
        rate: float = 0.5,
        force_tokens: List[str] | None = None,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "prompt": prompt,
                "rate": rate,
                "force_tokens": list(force_tokens or []),
            }
        )
        words = prompt.split()
        forced = set(force_tokens or [])
        keep_target = max(1, round(len(words) * rate))
        kept: List[str] = []
        for idx, word in enumerate(words):
            if any(tok in word for tok in forced if len(tok) > 1):
                kept.append(word)
            elif len(kept) < keep_target and (idx % 2 == 0 or rate >= 0.7):
                kept.append(word)
        if not kept and words:
            kept = words[:1]
        return {"compressed_prompt": " ".join(kept)}


def test_empty_and_invalid_prompts_raise() -> None:
    engine = PromptCompressionEngine(compressor=_FakeLLMLinguaCompressor(), device="cpu")

    with pytest.raises(ValueError, match="empty"):
        engine.compress("")
    with pytest.raises(ValueError, match="empty"):
        engine.compress("   \n\t  ")
    with pytest.raises(TypeError, match="str"):
        engine.compress(12345)  # type: ignore[arg-type]


def test_very_short_prompt_skips_compression() -> None:
    fake = _FakeLLMLinguaCompressor()
    engine = PromptCompressionEngine(compressor=fake, device="cpu")

    short_prompt = "Summarize this short note."
    result = engine.compress(short_prompt, rate=0.5)
    assert result.skipped_compression is True
    assert result.compressed_prompt == short_prompt
    assert result.original_prompt == short_prompt
    assert result.metrics.tokens_saved == 0
    assert result.note is not None
    assert len(fake.calls) == 0


def test_long_paragraph_and_different_rates() -> None:
    fake = _FakeLLMLinguaCompressor()
    engine = PromptCompressionEngine(compressor=fake, device="cpu")

    long_prompt = (
        "Distributed systems engineers carefully monitor tail latency, connection pooling, "
        "request timeouts, exponential backoff retries, circuit breakers, and horizontal "
        "autoscaling across Kubernetes clusters during peak traffic windows every day."
    )
    res_30 = engine.compress(long_prompt, rate=0.3)
    res_50 = engine.compress(long_prompt, rate=0.5)
    res_70 = engine.compress(long_prompt, rate=0.7)

    assert res_30.skipped_compression is False
    assert res_30.metrics.compressed_tokens <= res_50.metrics.compressed_tokens
    assert res_50.metrics.compressed_tokens <= res_70.metrics.compressed_tokens
    assert res_30.metrics.compressed_tokens < res_30.metrics.original_tokens
    assert "\n" in fake.calls[0]["force_tokens"]
    assert "?" in fake.calls[0]["force_tokens"]
    # Original prompt is never mutated.
    assert res_50.original_prompt == long_prompt


def test_technical_prompt_with_code_numbers_and_urls() -> None:
    fake = _FakeLLMLinguaCompressor()
    engine = PromptCompressionEngine(compressor=fake, device="cpu")

    code_block = "```python\nasync def fetch(uid: str):\n    return await db.get(uid)\n```"
    url = "https://docs.example.com/runbooks/p99-latency"
    prompt = (
        f"Keep p99 latency strictly below 180 ms at 1250 req/s and review {url} "
        f"before deploying changes to `redis_client` with retries capped at 3 attempts.\n"
        f"{code_block}\n"
        "Explain how to stabilize performance without disabling TLS 1.3 verification."
    )
    result = engine.compress(
        prompt,
        rate=0.4,
        preserve_code=True,
        preserve_urls=True,
        protected_phrases=["180 ms", "1250 req/s", "TLS 1.3", "3 attempts"],
    )

    assert code_block in result.compressed_prompt
    assert "`redis_client`" in result.compressed_prompt
    assert url in result.compressed_prompt
    for phrase in ("180 ms", "1250 req/s", "TLS 1.3", "3 attempts"):
        assert phrase in result.compressed_prompt
    assert result.preserved_items_count == 7


def test_invalid_rates_raise_clear_errors() -> None:
    engine = PromptCompressionEngine(compressor=_FakeLLMLinguaCompressor(), device="cpu")
    for bad_rate in (0.0, 0.05, 0.95, 1.0, -0.3):
        with pytest.raises(ValueError, match="rate"):
            engine.compress("Some valid prompt text here.", rate=bad_rate)
    with pytest.raises(TypeError, match="rate"):
        engine.compress("Some valid prompt text here.", rate=True)  # type: ignore[arg-type]


def test_model_loader_caches_singleton_and_handles_errors() -> None:
    LLMLinguaModelLoader.clear_cache()
    factory = MagicMock(return_value=_FakeLLMLinguaCompressor())

    loader_a = LLMLinguaModelLoader(
        model_name=DEFAULT_MODEL_NAME,
        device="cpu",
        compressor_factory=factory,
    )
    loader_b = LLMLinguaModelLoader(
        model_name=DEFAULT_MODEL_NAME,
        device="cpu",
        compressor_factory=factory,
    )
    inst_a = loader_a.load()
    inst_b = loader_b.load()
    assert inst_a is inst_b
    assert factory.call_count == 1

    # Generic load error raises ModelLoadError (no silent fallback).
    LLMLinguaModelLoader.clear_cache()
    failing_factory = MagicMock(side_effect=RuntimeError("network unreachable"))
    loader_fail = LLMLinguaModelLoader(
        model_name=DEFAULT_MODEL_NAME,
        device="cpu",
        compressor_factory=failing_factory,
    )
    with pytest.raises(ModelLoadError, match="Failed to load LLMLingua-2 model"):
        loader_fail.load()

    # CUDA OOM raises CudaOOMError.
    LLMLinguaModelLoader.clear_cache()
    oom_factory = MagicMock(side_effect=RuntimeError("CUDA out of memory. Tried to allocate"))
    loader_oom = LLMLinguaModelLoader(
        model_name=DEFAULT_MODEL_NAME,
        device="cpu",
        compressor_factory=oom_factory,
    )
    with pytest.raises(CudaOOMError, match="CUDA out of memory"):
        loader_oom.load()

    LLMLinguaModelLoader.clear_cache()


def test_resolve_device_validation() -> None:
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") in {"cpu", "cuda"}
    with pytest.raises(ValueError, match="Invalid device"):
        resolve_device("tpu")


def test_compress_cuda_oom_raises_friendly_error() -> None:
    oom_compressor = MagicMock()
    oom_compressor.compress_prompt.side_effect = RuntimeError("CUDA out of memory")
    engine = PromptCompressionEngine(compressor=oom_compressor, device="cpu")
    long_text = (
        "This is a sufficiently long technical prompt describing Kubernetes autoscaling, "
        "connection pooling, timeout budgets, observability, and circuit breaking."
    )
    with pytest.raises(CudaOOMError, match="CUDA out of memory"):
        engine.compress(long_text, rate=0.5)


def test_cli_mutual_exclusion_and_file_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Neither --input nor --text must fail argparse cleanly.
    with pytest.raises(SystemExit):
        cli_main(["--rate", "0.5"])

    # Both --input and --text must fail argparse cleanly.
    with pytest.raises(SystemExit):
        cli_main(["--input", "a.txt", "--text", "hello"])

    # Missing file returns exit code 2.
    exit_code = cli_main(["--input", str(tmp_path / "missing.txt"), "--rate", "0.5"])
    assert exit_code == 2
    assert "Error:" in capsys.readouterr().err


def test_respects_llmlingua_max_force_token_limit() -> None:
    fake = _FakeLLMLinguaCompressor()
    fake.max_force_token = 4  # type: ignore[attr-defined]
    engine = PromptCompressionEngine(compressor=fake, device="cpu")

    prompt = (
        "Check `alpha`, `beta`, `gamma`, `delta`, and `epsilon` before deploying "
        "this sufficiently long Kubernetes microservice latency optimization prompt."
    )
    result = engine.compress(prompt, rate=0.5, preserve_code=True)
    assert len(fake.calls[0]["force_tokens"]) == 4
    # Even unforced placeholders must be restored cleanly in original order.
    for ident in ("`alpha`", "`beta`", "`gamma`", "`delta`", "`epsilon`"):
        assert ident in result.compressed_prompt
