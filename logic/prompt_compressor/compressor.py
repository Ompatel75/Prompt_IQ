"""Compatibility shim exposing PromptCompressor for callers using the previous API."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from prompt_compressor.engine import PromptCompressionEngine
from prompt_compressor.model_loader import DEFAULT_MODEL_NAME


class PromptCompressor:
    """
    Thin adapter around PromptCompressionEngine preserving the legacy
    `PromptCompressor().compress(text=..., compression_ratio=...)` interface.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = "auto",
    ) -> None:
        self._engine = PromptCompressionEngine(
            model_name=model_name,
            device=device,
        )
        self.model_name = self._engine.model_name

    @property
    def device(self) -> str:
        """Return the active compute device ('cpu' or 'cuda')."""
        return self._engine.device

    def compress(
        self,
        text: str,
        compression_ratio: float = 0.5,
        preserve_code: bool = True,
        preserve_urls: bool = True,
        protected_phrases: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Compress `text` using LLMLingua-2 and return a flat metrics dict."""
        result = self._engine.compress(
            prompt=text,
            rate=compression_ratio,
            preserve_code=preserve_code,
            preserve_urls=preserve_urls,
            protected_phrases=protected_phrases,
        )
        m = result.metrics
        return {
            "original_text": result.original_prompt,
            "compressed_text": result.compressed_prompt,
            "original_tokens": m.original_tokens,
            "compressed_tokens": m.compressed_tokens,
            "compression_ratio": m.retention_ratio,
            "target_compression_ratio": m.target_rate,
            "reduction_percentage": m.token_reduction_pct,
            "processing_time_seconds": m.execution_time_seconds,
        }
