"""Token-level surprisal, perplexity, and importance scoring using a causal language model."""

from __future__ import annotations

import math
import string
from dataclasses import dataclass
from typing import List, Optional, Sequence

from prompt_compressor.models.language_model import LanguageModelManager
from prompt_compressor.scoring.token_protection import (
    detect_filler_tokens,
    detect_protected_tokens,
)
from prompt_compressor.tokenizer.tokenization import PromptTokenizer, TokenizationResult

_PUNCTUATION_CHARS = set(string.punctuation)
_SENTENCE_END_CHARS = {".", "!", "?"}


@dataclass(frozen=True)
class TokenScore:
    """
    Holds raw surprisal, perplexity, and derived importance metadata for a single token.

    Surprisal S(t_i) = -log P(t_i | context) measures how unexpected a token is
    to the language model, and perplexity PPL(t_i) = exp(S(t_i)) is the metric
    used directly in the LLMLingua paper (Eq. 5-7). Importance score is kept
    as a separate field so smoothing and structural/semantic heuristics can
    evolve independently.
    """

    index: int
    token_id: int
    token_str: str
    decoded_text: str
    surprisal: float
    importance_score: float
    has_prior_context: bool
    is_special: bool
    is_punctuation: bool
    is_sentence_end: bool
    is_whitespace: bool
    starts_word: bool
    is_protected: bool = False
    is_filler: bool = False
    smoothed_surprisal: float = 0.0
    perplexity: float = 1.0


class TokenScorer:
    """Computes token-level surprisal, perplexity, and importance scores."""

    def __init__(
        self,
        model_manager: LanguageModelManager,
        tokenizer: PromptTokenizer,
    ) -> None:
        self.model_manager = model_manager
        self.tokenizer = tokenizer

    def score(
        self,
        tokenization: TokenizationResult,
        use_windowed_scoring: bool = True,
        window_size: int = 3,
    ) -> List[TokenScore]:
        """
        Score every token in a TokenizationResult.

        Args:
            tokenization: Output of PromptTokenizer.tokenize().
            use_windowed_scoring: When True, smooth each token's raw surprisal
                by averaging it with a centered window of neighboring tokens
                before computing `importance_score`. Raw `surprisal` and
                `perplexity` are always preserved on each TokenScore.
            window_size: Number of tokens in the smoothing window (default: 3).
                Must be >= 1.

        Returns:
            List of TokenScore objects aligned with tokenization.token_ids.
        """
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}.")

        token_ids = tokenization.token_ids
        if not token_ids:
            return []

        log_probs = self.model_manager.get_token_log_probs(token_ids)
        return self._build_token_scores(
            token_ids=token_ids,
            tokens=tokenization.tokens,
            log_probs=log_probs,
            use_windowed_scoring=use_windowed_scoring,
            window_size=window_size,
            index_offset=0,
        )

    def score_segment(
        self,
        prefix_token_ids: List[int],
        segment_token_ids: List[int],
        segment_tokens: Optional[Sequence[str]] = None,
        use_windowed_scoring: bool = True,
        window_size: int = 3,
        index_offset: int = 0,
    ) -> List[TokenScore]:
        """
        Score a segment conditioned on an already-compressed prefix (LLMLingua Eq. 5):

            p(s_{j,i} | s_{j,<i}, \\tilde{s}_{<j})

        Args:
            prefix_token_ids: Already-retained token IDs from previous segments.
            segment_token_ids: Token IDs of the current segment.
            segment_tokens: Optional token strings aligned with `segment_token_ids`.
            use_windowed_scoring: Smooth surprisal over a centered window if True.
            window_size: Smoothing window size (default: 3).
            index_offset: Global index offset to assign to `TokenScore.index`.

        Returns:
            List of TokenScore objects aligned with `segment_token_ids`.
        """
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}.")
        if not segment_token_ids:
            return []

        tokens = (
            list(segment_tokens)
            if segment_tokens is not None
            else self.tokenizer.tokenizer.convert_ids_to_tokens(segment_token_ids)
        )
        log_probs = self.model_manager.get_segment_log_probs(
            prefix_token_ids=prefix_token_ids,
            segment_token_ids=segment_token_ids,
        )
        return self._build_token_scores(
            token_ids=segment_token_ids,
            tokens=tokens,
            log_probs=log_probs,
            use_windowed_scoring=use_windowed_scoring,
            window_size=window_size,
            index_offset=index_offset,
            has_prefix=bool(prefix_token_ids),
        )

    def _build_token_scores(
        self,
        token_ids: Sequence[int],
        tokens: Sequence[str],
        log_probs: Sequence[Optional[float]],
        use_windowed_scoring: bool,
        window_size: int,
        index_offset: int = 0,
        has_prefix: bool = False,
    ) -> List[TokenScore]:
        """Convert token IDs and conditional log-probabilities into TokenScore objects."""
        decoded_pieces = [
            self.tokenizer.decode_single_token(token_id) for token_id in token_ids
        ]
        protected_mask = detect_protected_tokens(decoded_pieces)
        filler_mask = detect_filler_tokens(decoded_pieces)

        valid_surprisals = [
            max(0.0, -float(lp)) for lp in log_probs if lp is not None
        ]
        mean_surprisal = (
            sum(valid_surprisals) / len(valid_surprisals)
            if valid_surprisals
            else 1.0
        )

        num_tokens = len(token_ids)
        is_special_flags = [
            self.tokenizer.is_special_token(tid) for tid in token_ids
        ]
        has_prior_flags = [
            (has_prefix or idx > 0) and log_probs[idx] is not None and not is_special_flags[idx]
            for idx in range(num_tokens)
        ]

        raw_surprisals: List[float] = []
        for idx in range(num_tokens):
            if is_special_flags[idx] or not has_prior_flags[idx]:
                raw_surprisals.append(0.0)
            else:
                raw_surprisals.append(max(0.0, -float(log_probs[idx])))  # type: ignore[arg-type]

        # Substitute mean_surprisal for context-less token 0 during smoothing so
        # it does not artificially drag down neighboring tokens.
        smoothing_basis = [
            mean_surprisal
            if (not is_special_flags[idx] and not has_prior_flags[idx])
            else raw_surprisals[idx]
            for idx in range(num_tokens)
        ]
        smoothed_surprisals = self._smooth_scores(
            scores=smoothing_basis,
            is_special_flags=is_special_flags,
            window_size=window_size,
        )

        scored_tokens: List[TokenScore] = []
        for idx, token_id in enumerate(token_ids):
            token_str = tokens[idx]
            decoded_text = decoded_pieces[idx]
            stripped = decoded_text.strip()

            is_special = is_special_flags[idx]
            is_whitespace = len(stripped) == 0
            is_punctuation = bool(stripped) and all(
                ch in _PUNCTUATION_CHARS for ch in stripped
            )
            is_sentence_end = bool(stripped) and stripped[-1] in _SENTENCE_END_CHARS

            starts_word = (
                idx == 0
                or decoded_text.startswith((" ", "\n", "\t"))
                or is_punctuation
                or is_whitespace
            )

            has_prior_context = has_prior_flags[idx]
            raw_surprisal = raw_surprisals[idx]
            smoothed_surprisal = 0.0 if is_special else smoothed_surprisals[idx]
            perplexity = 1.0 if is_special else math.exp(min(raw_surprisal, 50.0))

            is_protected = protected_mask[idx] and not is_special
            is_filler = filler_mask[idx] and not is_protected and not is_special

            if is_special:
                importance_score = 0.0
            elif not has_prior_context:
                base_score = smoothed_surprisal if use_windowed_scoring else mean_surprisal
                importance_score = self._compute_importance_score(
                    surprisal=base_score,
                    is_whitespace=is_whitespace,
                    is_punctuation=is_punctuation,
                    is_filler=is_filler,
                )
            else:
                base_score = smoothed_surprisal if use_windowed_scoring else raw_surprisal
                importance_score = self._compute_importance_score(
                    surprisal=base_score,
                    is_whitespace=is_whitespace,
                    is_punctuation=is_punctuation,
                    is_filler=is_filler,
                )

            scored_tokens.append(
                TokenScore(
                    index=index_offset + idx,
                    token_id=token_id,
                    token_str=token_str,
                    decoded_text=decoded_text,
                    surprisal=raw_surprisal,
                    importance_score=importance_score,
                    has_prior_context=has_prior_context,
                    is_special=is_special,
                    is_punctuation=is_punctuation,
                    is_sentence_end=is_sentence_end,
                    is_whitespace=is_whitespace,
                    starts_word=starts_word,
                    is_protected=is_protected,
                    is_filler=is_filler,
                    smoothed_surprisal=smoothed_surprisal,
                    perplexity=perplexity,
                )
            )

        return scored_tokens

    @staticmethod
    def _smooth_scores(
        scores: List[float],
        is_special_flags: List[bool],
        window_size: int,
    ) -> List[float]:
        """Average each token's score with a centered window of neighboring tokens."""
        n = len(scores)
        if n == 0 or window_size <= 1:
            return list(scores)

        half_window = window_size // 2
        smoothed: List[float] = []
        for idx in range(n):
            if is_special_flags[idx]:
                smoothed.append(0.0)
                continue
            start = max(0, idx - half_window)
            end = min(n, idx + half_window + 1)
            neighbors = [
                scores[j] for j in range(start, end) if not is_special_flags[j]
            ]
            smoothed.append(sum(neighbors) / len(neighbors) if neighbors else 0.0)
        return smoothed

    @staticmethod
    def _compute_importance_score(
        surprisal: float,
        is_whitespace: bool,
        is_punctuation: bool,
        is_filler: bool = False,
    ) -> float:
        """
        Convert raw or smoothed surprisal into an importance score.

        Higher surprisal means less predictable, not automatically more
        semantically important. Pure whitespace and filler/hedge tokens are
        down-weighted so they do not displace content words, while punctuation
        is kept slightly attenuated so structural selection can decide.
        """
        if is_whitespace:
            return surprisal * 0.25
        if is_filler:
            return surprisal * 0.2
        if is_punctuation:
            return surprisal * 0.85
        return surprisal
