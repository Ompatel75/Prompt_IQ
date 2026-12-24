"""Core LLMLingua-2 Prompt Compression Engine."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from prompt_compressor.metrics import CompressionMetrics, compute_metrics
from prompt_compressor.model_loader import (
    DEFAULT_MODEL_NAME,
    CudaOOMError,
    LLMLinguaModelLoader,
    is_cuda_oom_error,
    resolve_device,
)
from prompt_compressor.preservation import (
    mask_preserved_content,
    restore_preserved_content,
)
from prompt_compressor.token_counter import TokenCounter

DEFAULT_RATE = 0.5
MIN_RATE = 0.1
MAX_RATE = 0.9
DEFAULT_FORCE_TOKENS: tuple[str, ...] = ("\n", "?")


@dataclass(frozen=True)
class CompressionResult:
    """Complete output of a single prompt compression call."""

    original_prompt: str
    compressed_prompt: str
    metrics: CompressionMetrics
    model_name: str
    device: str
    preserved_items_count: int
    force_tokens_used: List[str]
    skipped_compression: bool = False
    note: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize result and metrics to a JSON-friendly dictionary."""
        return {
            "original_prompt": self.original_prompt,
            "compressed_prompt": self.compressed_prompt,
            "model_name": self.model_name,
            "device": self.device,
            "preserved_items_count": self.preserved_items_count,
            "force_tokens_used": list(self.force_tokens_used),
            "skipped_compression": self.skipped_compression,
            "note": self.note,
            "metrics": self.metrics.to_dict(),
        }


def validate_rate(rate: float) -> float:
    """Validate that compression retention `rate` is a float in [0.1, 0.9]."""
    if isinstance(rate, bool) or not isinstance(rate, (int, float)):
        raise TypeError(f"rate must be a float between {MIN_RATE} and {MAX_RATE}, got {type(rate).__name__}.")
    rate_float = float(rate)
    if not (MIN_RATE <= rate_float <= MAX_RATE):
        raise ValueError(
            f"rate must be between {MIN_RATE} and {MAX_RATE} inclusive, got {rate}."
        )
    return rate_float


def _merge_force_tokens(
    base_tokens: Sequence[str],
    extra_tokens: Optional[Sequence[str]],
    placeholders: Sequence[str],
) -> List[str]:
    """Combine default, user, and placeholder force tokens while preserving order."""
    merged: List[str] = []
    seen: set[str] = set()
    for group in (base_tokens, extra_tokens or (), placeholders):
        for tok in group:
            if tok and tok not in seen:
                seen.add(tok)
                merged.append(tok)
    return merged


class PromptCompressionEngine:
    """
    Modular prompt compression engine powered by Microsoft's official LLMLingua-2
    library and token-classification model:

        microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank

    The underlying model is loaded once via `LLMLinguaModelLoader` and reused for
    all subsequent `compress()` calls. Semantic preservation is best-effort and
    not mathematically guaranteed; exact preservation is available for code blocks,
    inline code, URLs, and user-specified phrases via placeholder masking and
    `force_tokens`.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = "auto",
        compressor: Optional[Any] = None,
        loader: Optional[LLMLinguaModelLoader] = None,
        token_counter: Optional[TokenCounter] = None,
    ) -> None:
        self.model_name = model_name
        self.token_counter = token_counter or TokenCounter()

        if compressor is not None:
            # Injected compressor (useful for unit tests or custom wrappers).
            self._compressor: Optional[Any] = compressor
            self._loader: Optional[LLMLinguaModelLoader] = None
            self.device = resolve_device(device) if device in {"auto", "cpu", "cuda"} else device
        else:
            self._compressor = None
            self._loader = loader or LLMLinguaModelLoader(
                model_name=model_name,
                device=device,
            )
            self.device = self._loader.resolved_device

    def _get_compressor(self) -> Any:
        """Return the loaded LLMLingua-2 compressor, loading it lazily once."""
        if self._compressor is None:
            assert self._loader is not None
            self._compressor = self._loader.load()
        return self._compressor

    def preload(self) -> None:
        """Eagerly load the LLMLingua-2 model into memory."""
        self._get_compressor()

    def compress(
        self,
        prompt: str,
        rate: float = DEFAULT_RATE,
        force_tokens: Optional[Sequence[str]] = None,
        preserve_code: bool = True,
        preserve_urls: bool = True,
        protected_phrases: Optional[Sequence[str]] = None,
        min_tokens_to_compress: int = 20,
    ) -> CompressionResult:
        """
        Compress `prompt` using LLMLingua-2 while keeping original prompt unchanged.

        Args:
            prompt: Input prompt text to compress.
            rate: Target retention rate in [0.1, 0.9]. Lower values compress harder.
            force_tokens: Additional tokens passed to LLMLingua-2 `force_tokens`
                (merged with default `["\\n", "?"]`).
            preserve_code: Preserve fenced code blocks and inline code exactly.
            preserve_urls: Preserve HTTP/HTTPS URLs exactly.
            protected_phrases: User-specified phrases/identifiers to preserve exactly.
            min_tokens_to_compress: Prompts shorter than this token count are returned
                unchanged with an explanatory note.

        Returns:
            CompressionResult with original prompt, compressed prompt, and metrics.

        Raises:
            TypeError: If `prompt` is not a string or `rate` is not numeric.
            ValueError: If `prompt` is empty/whitespace-only or `rate` is out of range.
            CudaOOMError: If CUDA runs out of memory during compression.
        """
        start_time = time.perf_counter()

        if not isinstance(prompt, str):
            raise TypeError(f"Expected 'prompt' to be a str, got {type(prompt).__name__}.")
        if not prompt.strip():
            raise ValueError("Prompt is empty or contains only whitespace.")

        validated_rate = validate_rate(rate)
        original_tokens = self.token_counter.count(prompt)

        # Short prompts often lose clarity with little token savings.
        if original_tokens < min_tokens_to_compress:
            elapsed = time.perf_counter() - start_time
            metrics = compute_metrics(
                original_text=prompt,
                compressed_text=prompt,
                token_counter=self.token_counter,
                execution_time_seconds=elapsed,
                target_rate=validated_rate,
            )
            return CompressionResult(
                original_prompt=prompt,
                compressed_prompt=prompt,
                metrics=metrics,
                model_name=self.model_name,
                device=self.device,
                preserved_items_count=0,
                force_tokens_used=list(DEFAULT_FORCE_TOKENS),
                skipped_compression=True,
                note=(
                    f"Prompt has {original_tokens} approximate tokens (< {min_tokens_to_compress}); "
                    "returned unchanged because compression may not be beneficial."
                ),
            )

        masking = mask_preserved_content(
            text=prompt,
            preserve_code=preserve_code,
            preserve_urls=preserve_urls,
            protected_phrases=protected_phrases,
        )
        effective_force_tokens = _merge_force_tokens(
            base_tokens=DEFAULT_FORCE_TOKENS,
            extra_tokens=force_tokens,
            placeholders=masking.placeholders,
        )

        compressor = self._get_compressor()
        max_force = getattr(compressor, "max_force_token", None)
        if isinstance(max_force, int) and max_force > 0 and len(effective_force_tokens) > max_force:
            # Cap to llmlingua's added-token limit; restore_preserved_content()
            # still guarantees any unforced placeholders are restored in order.
            effective_force_tokens = effective_force_tokens[:max_force]

        try:
            raw_result = compressor.compress_prompt(
                masking.masked_text,
                rate=validated_rate,
                force_tokens=effective_force_tokens,
            )
        except Exception as exc:
            if is_cuda_oom_error(exc):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise CudaOOMError(
                    "CUDA out of memory during prompt compression. "
                    "Try a shorter prompt or run with device='cpu'."
                ) from exc
            raise

        compressed_masked = (
            raw_result["compressed_prompt"]
            if isinstance(raw_result, dict)
            else str(raw_result)
        )
        compressed_prompt = restore_preserved_content(compressed_masked, masking).strip()

        elapsed = time.perf_counter() - start_time
        metrics = compute_metrics(
            original_text=prompt,
            compressed_text=compressed_prompt,
            token_counter=self.token_counter,
            execution_time_seconds=elapsed,
            target_rate=validated_rate,
        )

        return CompressionResult(
            original_prompt=prompt,
            compressed_prompt=compressed_prompt,
            metrics=metrics,
            model_name=self.model_name,
            device=self.device,
            preserved_items_count=len(masking.items),
            force_tokens_used=effective_force_tokens,
            skipped_compression=False,
            note=None,
        )

    def compress_file(
        self,
        file_path: str | Path,
        rate: float = DEFAULT_RATE,
        force_tokens: Optional[Sequence[str]] = None,
        preserve_code: bool = True,
        preserve_urls: bool = True,
        protected_phrases: Optional[Sequence[str]] = None,
        min_tokens_to_compress: int = 20,
    ) -> CompressionResult:
        """Read a UTF-8 text file and compress its contents without modifying the file."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        if not path.is_file():
            raise ValueError(f"Input path is not a file: {path}")

        text = path.read_text(encoding="utf-8")
        if not text.strip():
            raise ValueError(f"Input file is empty: {path}")

        return self.compress(
            prompt=text,
            rate=rate,
            force_tokens=force_tokens,
            preserve_code=preserve_code,
            preserve_urls=preserve_urls,
            protected_phrases=protected_phrases,
            min_tokens_to_compress=min_tokens_to_compress,
        )
