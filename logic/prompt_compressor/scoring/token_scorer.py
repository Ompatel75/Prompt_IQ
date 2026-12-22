"""Token-level surprisal and importance scoring using a causal language model."""

from __future__ import annotations

import string
from dataclasses import dataclass
from typing import List, Optional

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
    Holds raw surprisal and derived importance metadata for a single token.

    Surprisal S(t_i) = -log P(t_i | t_0, ..., t_{i-1}) measures how unexpected
    a token is to the language model. Importance score is kept as a separate
    field so structural and semantic heuristics can evolve independently.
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


class TokenScorer:
    """Computes token-level surprisal and importance scores."""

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
                before computing `importance_score`. Raw `surprisal` is always
                preserved on each TokenScore.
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
        decoded_pieces = [
            self.tokenizer.decode_single_token(token_id) for token_id in token_ids
        ]
        protected_mask = detect_protected_tokens(decoded_pieces)
        filler_mask = detect_filler_tokens(decoded_pieces)

        # Compute raw surprisal per token and mean surprisal across valid tokens
        # (used as a neutral baseline for token 0, which has no prior context).
        valid_surprisals = [
            max(0.0, -float(lp)) for lp in log_probs[1:] if lp is not None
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
            idx > 0 and log_probs[idx] is not None and not is_special_flags[idx]
            for idx in range(num_tokens)
        ]

        raw_surprisals: List[float] = []
        for idx in range(num_tokens):
            if is_special_flags[idx] or not has_prior_flags[idx]:
                raw_surprisals.append(0.0)
            else:
                raw_surprisals.append(max(0.0, -float(log_probs[idx])))  # type: ignore[arg-type]

        # Build the sequence used for smoothing: substitute mean_surprisal for
        # token 0 so it does not artificially drag down neighboring tokens.
        smoothing_basis = [
            mean_surprisal if (not is_special_flags[idx] and not has_prior_flags[idx]) else raw_surprisals[idx]
            for idx in range(num_tokens)
        ]
        smoothed_surprisals = self._smooth_scores(
            scores=smoothing_basis,
            is_special_flags=is_special_flags,
            window_size=window_size,
        )

        scored_tokens: List[TokenScore] = []
        for idx, token_id in enumerate(token_ids):
            token_str = tokenization.tokens[idx]
            decoded_text = decoded_pieces[idx]
            stripped = decoded_text.strip()

            is_special = is_special_flags[idx]
            is_whitespace = len(stripped) == 0
            is_punctuation = bool(stripped) and all(
                ch in _PUNCTUATION_CHARS for ch in stripped
            )
            is_sentence_end = bool(stripped) and stripped[-1] in _SENTENCE_END_CHARS

            # In GPT-2 BPE, tokens starting a new word typically begin with 'Ġ'
            # (decoded leading space) or appear at index 0 / after whitespace/punctuation.
            starts_word = (
                idx == 0
                or decoded_text.startswith((" ", "\n", "\t"))
                or is_punctuation
                or is_whitespace
            )

            has_prior_context = has_prior_flags[idx]
            raw_surprisal = raw_surprisals[idx]
            smoothed_surprisal = 0.0 if is_special else smoothed_surprisals[idx]

            is_protected = protected_mask[idx] and not is_special
            is_filler = filler_mask[idx] and not is_protected and not is_special

            if is_special:
                importance_score = 0.0
            elif not has_prior_context:
                # First token has no prior context; anchor its importance to the
                # sequence mean (or smoothed neighborhood if enabled).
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
                    index=idx,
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
