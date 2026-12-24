"""Unit tests for exact code, URL, and phrase preservation."""

from __future__ import annotations

import sys
from pathlib import Path

_LOGIC_DIR = str(Path(__file__).resolve().parent.parent)
if _LOGIC_DIR not in sys.path:
    sys.path.insert(0, _LOGIC_DIR)

from prompt_compressor.preservation import (
    mask_preserved_content,
    restore_preserved_content,
)


def test_preserves_fenced_and_inline_code_exact() -> None:
    code_block = "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```"
    text = (
        f"Review this helper {code_block} and make sure `Idempotency-Key` is checked "
        "before retrying requests."
    )
    masked = mask_preserved_content(text, preserve_code=True, preserve_urls=False)
    assert code_block not in masked.masked_text
    assert "`Idempotency-Key`" not in masked.masked_text
    assert len(masked.items) == 2

    restored = restore_preserved_content(masked.masked_text, masked)
    assert code_block in restored
    assert "`Idempotency-Key`" in restored
    assert restored.index(code_block) < restored.index("`Idempotency-Key`")


def test_preserves_urls_and_user_phrases_in_order() -> None:
    url = "https://docs.example.com/runbooks/latency-spikes"
    text = (
        f"First read {url}, then inspect user_profile_cache and verify "
        "TLS 1.3 handshake latency stays under 180 ms."
    )
    masked = mask_preserved_content(
        text,
        preserve_code=True,
        preserve_urls=True,
        protected_phrases=["user_profile_cache", "TLS 1.3"],
    )
    assert [item.original_text for item in masked.items] == [
        url,
        "user_profile_cache",
        "TLS 1.3",
    ]

    restored = restore_preserved_content(masked.masked_text, masked)
    assert url in restored
    assert "user_profile_cache" in restored
    assert "TLS 1.3" in restored
    assert restored.index(url) < restored.index("user_profile_cache") < restored.index("TLS 1.3")


def test_restores_dropped_placeholders_and_spaced_placeholders() -> None:
    text = (
        "Check https://example.com/api and keep `auth_token` plus phrase CRITICAL_FLAG "
        "in the prompt."
    )
    masked = mask_preserved_content(
        text,
        preserve_code=True,
        preserve_urls=True,
        protected_phrases=["CRITICAL_FLAG"],
    )
    # Simulate tokenizer adding spaces inside placeholder 0, keeping 1, dropping 2.
    p0_spaced = " ".join(masked.items[0].placeholder)
    p1 = masked.items[1].placeholder
    simulated_compressed = f"Check {p0_spaced} keep {p1}"

    restored = restore_preserved_content(simulated_compressed, masked)
    assert "https://example.com/api" in restored
    assert "`auth_token`" in restored
    assert "CRITICAL_FLAG" in restored
    assert (
        restored.index("https://example.com/api")
        < restored.index("`auth_token`")
        < restored.index("CRITICAL_FLAG")
    )
