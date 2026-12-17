"""Token selection strategies for budget-constrained prompt compression."""

from __future__ import annotations

from typing import List, Set

from prompt_compressor.scoring.token_scorer import TokenScore


class TokenSelector:
    """
    Selects a subset of scored tokens to meet a target compression ratio
    while preserving original token order and basic sentence structure.
    """

    def __init__(
        self,
        anchor_bonus: float = 2.0,
        sentence_end_bonus: float = 1.5,
    ) -> None:
        self.anchor_bonus = anchor_bonus
        self.sentence_end_bonus = sentence_end_bonus

    @staticmethod
    def validate_compression_ratio(compression_ratio: float) -> None:
        """Ensure compression_ratio is a valid float in (0.0, 1.0]."""
        if isinstance(compression_ratio, bool) or not isinstance(
            compression_ratio, (int, float)
        ):
            raise TypeError(
                f"compression_ratio must be a float, got {type(compression_ratio).__name__}."
            )
        if compression_ratio <= 0.0 or compression_ratio > 1.0:
            raise ValueError(
                f"compression_ratio must be in the range (0.0, 1.0], got {compression_ratio}."
            )

    def select(
        self,
        scored_tokens: List[TokenScore],
        compression_ratio: float,
    ) -> List[TokenScore]:
        """
        Select tokens up to the target budget while preserving original order.

        Args:
            scored_tokens: List of TokenScore objects from TokenScorer.
            compression_ratio: Target fraction of original tokens to keep in (0.0, 1.0].

        Returns:
            Selected TokenScore objects in their original ascending index order.
        """
        self.validate_compression_ratio(compression_ratio)

        total_tokens = len(scored_tokens)
        if total_tokens == 0:
            return []

        if compression_ratio == 1.0:
            return list(scored_tokens)

        target_count = max(1, min(total_tokens, round(total_tokens * compression_ratio)))
        if target_count >= total_tokens:
            return list(scored_tokens)

        # Compute selection priority: importance_score + structural bonuses.
        priorities = [self._selection_priority(tok) for tok in scored_tokens]

        # Rank all indices by descending priority, breaking ties by original order.
        ranked_indices = sorted(
            range(total_tokens),
            key=lambda idx: (-priorities[idx], idx),
        )

        selected_set: Set[int] = set(ranked_indices[:target_count])

        # Repair orphan subword continuations so we don't emit broken word tails
        # when their root token was dropped.
        selected_set = self._repair_orphan_subwords(
            scored_tokens=scored_tokens,
            selected_set=selected_set,
            ranked_indices=ranked_indices,
            target_count=target_count,
        )

        ordered_indices = sorted(selected_set)
        return [scored_tokens[idx] for idx in ordered_indices]

    def _selection_priority(self, token: TokenScore) -> float:
        """Combine token importance with gentle structural preservation bonuses."""
        if token.is_special:
            return -1.0

        priority = token.importance_score
        if token.index == 0:
            priority += self.anchor_bonus
        if token.is_sentence_end:
            priority += self.sentence_end_bonus
        return priority

    @staticmethod
    def _repair_orphan_subwords(
        scored_tokens: List[TokenScore],
        selected_set: Set[int],
        ranked_indices: List[int],
        target_count: int,
    ) -> Set[int]:
        """
        Avoid keeping a mid-word BPE continuation if its preceding token was dropped.

        Replaces orphan continuation tokens with the highest-ranked unselected
        tokens that start a word or punctuation, keeping the total count <= target_count.
        """
        valid_selected: Set[int] = set()
        for idx in sorted(selected_set):
            tok = scored_tokens[idx]
            if tok.starts_word or (idx - 1) in valid_selected:
                valid_selected.add(idx)

        if len(valid_selected) < target_count:
            for idx in ranked_indices:
                if len(valid_selected) >= target_count:
                    break
                if idx in valid_selected:
                    continue
                tok = scored_tokens[idx]
                if tok.starts_word or (idx - 1) in valid_selected:
                    valid_selected.add(idx)

        return valid_selected
