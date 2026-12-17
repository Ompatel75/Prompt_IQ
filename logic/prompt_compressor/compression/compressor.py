"""Main PromptCompressor orchestration class."""

from __future__ import annotations

import re
import time
from typing import Any, Dict, Optional

from prompt_compressor.compression.token_selector import TokenSelector
from prompt_compressor.models.language_model import LanguageModelManager
from prompt_compressor.scoring.token_scorer import TokenScorer
from prompt_compressor.tokenizer.tokenization import PromptTokenizer
from prompt_compressor.utils.metrics import compute_compression_metrics

_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,!?;:])")


class PromptCompressor:
    """
    Token-level prompt compression engine inspired by LLMLingua.

    Uses a causal language model (GPT-2 Small by default) to estimate token
    surprisal and selectively retain the most informative tokens within a
    configurable token budget.
    """

    def __init__(
        self,
        model_name: str = "gpt2",
        device: Optional[str] = None,
        selector: Optional[TokenSelector] = None,
    ) -> None:
        self.model_name = model_name
        self.tokenizer = PromptTokenizer(model_name=model_name)
        self.model_manager = LanguageModelManager(model_name=model_name, device=device)
        self.scorer = TokenScorer(
            model_manager=self.model_manager,
            tokenizer=self.tokenizer,
        )
        self.selector = selector or TokenSelector()

    @property
    def device(self) -> str:
        """Return the active compute device ('cpu' or 'cuda')."""
        return str(self.model_manager.device)

    def compress(
        self,
        text: str,
        compression_ratio: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Compress an input prompt to a target fraction of its original tokens.

        Args:
            text: Input prompt text to compress.
            compression_ratio: Target fraction of tokens to retain, in (0.0, 1.0].

        Returns:
            Dictionary containing original_text, compressed_text, original_tokens,
            compressed_tokens, compression_ratio, target_compression_ratio,
            reduction_percentage, and processing_time_seconds.
        """
        start_time = time.perf_counter()

        if not isinstance(text, str):
            raise TypeError(f"Expected 'text' to be a str, got {type(text).__name__}.")

        self.selector.validate_compression_ratio(compression_ratio)

        tokenization = self.tokenizer.tokenize(text)
        original_tokens = tokenization.token_count

        if original_tokens == 0:
            elapsed = time.perf_counter() - start_time
            return compute_compression_metrics(
                original_text=text,
                compressed_text="",
                original_tokens=0,
                compressed_tokens=0,
                target_compression_ratio=compression_ratio,
                processing_time_seconds=elapsed,
            )

        # Very short inputs (1 token) cannot be compressed further without becoming empty.
        if original_tokens == 1 or compression_ratio == 1.0:
            elapsed = time.perf_counter() - start_time
            compressed_text = text.strip()
            compressed_tokens = self.tokenizer.count_tokens(compressed_text)
            return compute_compression_metrics(
                original_text=text,
                compressed_text=compressed_text,
                original_tokens=original_tokens,
                compressed_tokens=compressed_tokens,
                target_compression_ratio=compression_ratio,
                processing_time_seconds=elapsed,
            )

        scored_tokens = self.scorer.score(tokenization)
        selected_tokens = self.selector.select(
            scored_tokens=scored_tokens,
            compression_ratio=compression_ratio,
        )

        selected_ids = [tok.token_id for tok in selected_tokens]
        compressed_text = self._reconstruct_text(selected_ids)
        compressed_tokens = self.tokenizer.count_tokens(compressed_text)

        elapsed = time.perf_counter() - start_time
        return compute_compression_metrics(
            original_text=text,
            compressed_text=compressed_text,
            original_tokens=original_tokens,
            compressed_tokens=compressed_tokens,
            target_compression_ratio=compression_ratio,
            processing_time_seconds=elapsed,
        )

    def _reconstruct_text(self, token_ids: list[int]) -> str:
        """
        Decode selected token IDs into clean, readable text.

        Normalizes accidental double spaces or stray spaces before punctuation
        introduced when intermediate tokens are removed.
        """
        if not token_ids:
            return ""

        raw_text = self.tokenizer.decode(
            token_ids,
            clean_up_tokenization_spaces=False,
        )
        cleaned = _MULTI_SPACE_RE.sub(" ", raw_text)
        cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
        return cleaned.strip()
