"""Main PromptCompressor orchestration class."""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional

from prompt_compressor.compression.sentence_budget import SentenceBudgetAllocator
from prompt_compressor.compression.token_selector import TokenSelector
from prompt_compressor.models.language_model import LanguageModelManager
from prompt_compressor.scoring.token_scorer import TokenScore, TokenScorer
from prompt_compressor.tokenizer.tokenization import PromptTokenizer
from prompt_compressor.utils.metrics import compute_compression_metrics

_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,!?;:])")
_VALID_MODES = {"sentence_aware", "flat"}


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
        budget_allocator: Optional[SentenceBudgetAllocator] = None,
    ) -> None:
        self.model_name = model_name
        self.tokenizer = PromptTokenizer(model_name=model_name)
        self.model_manager = LanguageModelManager(model_name=model_name, device=device)
        self.scorer = TokenScorer(
            model_manager=self.model_manager,
            tokenizer=self.tokenizer,
        )
        self.selector = selector or TokenSelector()
        self.budget_allocator = budget_allocator or SentenceBudgetAllocator()

    @property
    def device(self) -> str:
        """Return the active compute device ('cpu' or 'cuda')."""
        return str(self.model_manager.device)

    def compress(
        self,
        text: str,
        compression_ratio: float = 0.5,
        mode: str = "sentence_aware",
        use_windowed_scoring: bool = True,
        window_size: int = 3,
        iterative: bool = False,
        max_iterations: int = 3,
    ) -> Dict[str, Any]:
        """
        Compress an input prompt to a target fraction of its original tokens.

        Args:
            text: Input prompt text to compress.
            compression_ratio: Target fraction of tokens to retain, in (0.0, 1.0].
            mode: Selection strategy:
                - "sentence_aware" (default): allocates per-sentence budgets based
                  on coarse sentence importance before token selection.
                - "flat": applies global token-level selection across the full text.
            use_windowed_scoring: If True, smooth each token's raw surprisal over
                a neighborhood window before ranking.
            window_size: Size of the smoothing window (default: 3).
            iterative: If True, compress in multiple progressive passes,
                re-tokenizing and re-scoring the reduced text after each pass.
            max_iterations: Maximum number of refinement passes when `iterative=True`
                (default: 3).

        Returns:
            Dictionary containing original_text, compressed_text, original_tokens,
            compressed_tokens, compression_ratio, target_compression_ratio,
            reduction_percentage, processing_time_seconds, mode,
            protected_token_count, and iterations_run.
        """
        start_time = time.perf_counter()

        if not isinstance(text, str):
            raise TypeError(f"Expected 'text' to be a str, got {type(text).__name__}.")
        if mode not in _VALID_MODES:
            raise ValueError(
                f"Invalid mode '{mode}'. Expected one of {sorted(_VALID_MODES)}."
            )
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
            raise ValueError(f"max_iterations must be an integer >= 1, got {max_iterations}.")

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
                mode=mode,
                protected_token_count=0,
                iterations_run=1,
            )

        # Very short inputs (1 token) or ratio 1.0 cannot be compressed further.
        if original_tokens == 1 or compression_ratio == 1.0:
            elapsed = time.perf_counter() - start_time
            compressed_text = text.strip()
            compressed_tokens = self.tokenizer.count_tokens(compressed_text)
            scored = self.scorer.score(
                tokenization,
                use_windowed_scoring=use_windowed_scoring,
                window_size=window_size,
            )
            protected_count = sum(1 for tok in scored if tok.is_protected)
            return compute_compression_metrics(
                original_text=text,
                compressed_text=compressed_text,
                original_tokens=original_tokens,
                compressed_tokens=compressed_tokens,
                target_compression_ratio=compression_ratio,
                processing_time_seconds=elapsed,
                mode=mode,
                protected_token_count=protected_count,
                iterations_run=1,
            )

        target_token_count = max(1, min(original_tokens, round(original_tokens * compression_ratio)))

        if not iterative or max_iterations == 1:
            scored_tokens = self.scorer.score(
                tokenization,
                use_windowed_scoring=use_windowed_scoring,
                window_size=window_size,
            )
            selected_tokens = self._select_tokens(
                scored_tokens=scored_tokens,
                compression_ratio=compression_ratio,
                mode=mode,
            )
            protected_count = sum(1 for tok in selected_tokens if tok.is_protected)
            compressed_text = self._reconstruct_text(
                [tok.token_id for tok in selected_tokens]
            )
            compressed_tokens = self.tokenizer.count_tokens(compressed_text)
            iterations_run = 1
        else:
            current_tokenization = tokenization
            compressed_text = text
            protected_count = 0
            iterations_run = 0

            for step in range(max_iterations):
                current_count = current_tokenization.token_count
                if current_count <= target_token_count:
                    break

                remaining_steps = max_iterations - step
                if remaining_steps <= 1:
                    step_target = target_token_count
                else:
                    # Geometric schedule spreads reduction smoothly across passes
                    # while ensuring at least 1 token of progress per step when possible.
                    raw_ratio = (target_token_count / current_count) ** (1.0 / remaining_steps)
                    step_target = max(
                        target_token_count,
                        min(current_count - 1, round(current_count * raw_ratio)),
                    )
                step_ratio = max(1e-6, min(1.0, step_target / current_count))

                scored_tokens = self.scorer.score(
                    current_tokenization,
                    use_windowed_scoring=use_windowed_scoring,
                    window_size=window_size,
                )
                selected_tokens = self._select_tokens(
                    scored_tokens=scored_tokens,
                    compression_ratio=step_ratio,
                    mode=mode,
                )
                protected_count = sum(1 for tok in selected_tokens if tok.is_protected)
                candidate_text = self._reconstruct_text(
                    [tok.token_id for tok in selected_tokens]
                )
                candidate_tokenization = self.tokenizer.tokenize(candidate_text)
                iterations_run += 1

                # Stop early if reconstruction stopped shrinking (e.g. only protected tokens remain).
                if candidate_tokenization.token_count >= current_count:
                    compressed_text = candidate_text
                    current_tokenization = candidate_tokenization
                    break

                compressed_text = candidate_text
                current_tokenization = candidate_tokenization

                if current_tokenization.token_count <= target_token_count:
                    break

            compressed_tokens = current_tokenization.token_count
            if iterations_run == 0:
                iterations_run = 1

        elapsed = time.perf_counter() - start_time
        return compute_compression_metrics(
            original_text=text,
            compressed_text=compressed_text,
            original_tokens=original_tokens,
            compressed_tokens=compressed_tokens,
            target_compression_ratio=compression_ratio,
            processing_time_seconds=elapsed,
            mode=mode,
            protected_token_count=protected_count,
            iterations_run=iterations_run,
        )

    def _select_tokens(
        self,
        scored_tokens: List[TokenScore],
        compression_ratio: float,
        mode: str,
    ) -> List[TokenScore]:
        """Dispatch token selection to sentence-aware or flat strategy."""
        if mode == "sentence_aware":
            return self.budget_allocator.select(
                scored_tokens=scored_tokens,
                compression_ratio=compression_ratio,
                selector=self.selector,
            )
        return self.selector.select(
            scored_tokens=scored_tokens,
            compression_ratio=compression_ratio,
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
