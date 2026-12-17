"""Token-level surprisal and importance scoring using a causal language model."""

from __future__ import annotations

import string
from dataclasses import dataclass
from typing import List, Optional

from prompt_compressor.models.language_model import LanguageModelManager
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


class TokenScorer:
    """Computes token-level surprisal and importance scores."""

    def __init__(
        self,
        model_manager: LanguageModelManager,
        tokenizer: PromptTokenizer,
    ) -> None:
        self.model_manager = model_manager
        self.tokenizer = tokenizer

    def score(self, tokenization: TokenizationResult) -> List[TokenScore]:
        """
        Score every token in a TokenizationResult.

        Args:
            tokenization: Output of PromptTokenizer.tokenize().

        Returns:
            List of TokenScore objects aligned with tokenization.token_ids.
        """
        token_ids = tokenization.token_ids
        if not token_ids:
            return []

        log_probs = self.model_manager.get_token_log_probs(token_ids)

        # Compute mean surprisal across valid tokens to use as a neutral baseline
        # for the first token (which has no prior context).
        valid_surprisals = [
            -lp for lp in log_probs[1:] if lp is not None
        ]
        mean_surprisal = (
            sum(valid_surprisals) / len(valid_surprisals)
            if valid_surprisals
            else 1.0
        )

        scored_tokens: List[TokenScore] = []
        for idx, token_id in enumerate(token_ids):
            token_str = tokenization.tokens[idx]
            decoded_text = self.tokenizer.decode_single_token(token_id)
            stripped = decoded_text.strip()

            is_special = self.tokenizer.is_special_token(token_id)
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

            lp: Optional[float] = log_probs[idx]
            has_prior_context = idx > 0 and lp is not None and not is_special

            if is_special:
                surprisal = 0.0
                importance_score = 0.0
            elif not has_prior_context:
                # First token has no prior context; assign neutral surprisal 0.0
                # and anchor importance equal to the sequence mean so it isn't
                # unfairly penalized.
                surprisal = 0.0
                importance_score = mean_surprisal
            else:
                surprisal = max(0.0, -float(lp))
                importance_score = self._compute_importance_score(
                    surprisal=surprisal,
                    is_whitespace=is_whitespace,
                    is_punctuation=is_punctuation,
                )

            scored_tokens.append(
                TokenScore(
                    index=idx,
                    token_id=token_id,
                    token_str=token_str,
                    decoded_text=decoded_text,
                    surprisal=surprisal,
                    importance_score=importance_score,
                    has_prior_context=has_prior_context,
                    is_special=is_special,
                    is_punctuation=is_punctuation,
                    is_sentence_end=is_sentence_end,
                    is_whitespace=is_whitespace,
                    starts_word=starts_word,
                )
            )

        return scored_tokens

    @staticmethod
    def _compute_importance_score(
        surprisal: float,
        is_whitespace: bool,
        is_punctuation: bool,
    ) -> float:
        """
        Convert raw surprisal into an importance score.

        Higher surprisal means less predictable, not automatically more
        semantically important. Pure whitespace tokens are down-weighted so
        they do not displace content words, while punctuation is kept neutral
        so structural selection can decide whether to preserve it.
        """
        if is_whitespace:
            return surprisal * 0.25
        if is_punctuation:
            return surprisal * 0.85
        return surprisal
