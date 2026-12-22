"""Token selection strategies for budget-constrained prompt compression."""

from __future__ import annotations

from typing import List, Set

from prompt_compressor.scoring.token_scorer import TokenScore


class TokenSelector:
    """
    Selects a subset of scored tokens to meet a target compression ratio
    while preserving protected tokens, original token order, and basic
    sentence structure.
    """

    def __init__(
        self,
        anchor_bonus: float = 2.0,
        sentence_end_bonus: float = 1.5,
        filler_penalty: float = 100.0,
    ) -> None:
        self.anchor_bonus = anchor_bonus
        self.sentence_end_bonus = sentence_end_bonus
        self.filler_penalty = filler_penalty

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

        Protected tokens are always kept regardless of their surprisal rank.
        Remaining budget is filled with the highest-priority unprotected tokens,
        while filler/hedge words are pushed to the back so they are dropped first.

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
        return self.select_with_budget(
            scored_tokens=scored_tokens,
            target_count=target_count,
        )

    def select_with_budget(
        self,
        scored_tokens: List[TokenScore],
        target_count: int,
    ) -> List[TokenScore]:
        """
        Select tokens targeting an exact integer token budget.

        If the number of protected tokens exceeds `target_count`, all protected
        tokens are still retained (never exceeding `len(scored_tokens)`).
        """
        total_tokens = len(scored_tokens)
        if total_tokens == 0:
            return []

        clamped_budget = max(0, min(total_tokens, target_count))
        if clamped_budget >= total_tokens:
            return list(scored_tokens)

        # Force-include all protected tokens regardless of surprisal rank.
        protected_set: Set[int] = {
            pos
            for pos, tok in enumerate(scored_tokens)
            if tok.is_protected and not tok.is_special
        }

        if len(protected_set) >= clamped_budget:
            # All budget (or more) is consumed by protected tokens.
            ordered_indices = sorted(protected_set)
            return [scored_tokens[pos] for pos in ordered_indices]

        # Compute selection priority for unprotected tokens.
        unprotected_positions = [
            pos
            for pos in range(total_tokens)
            if pos not in protected_set and not scored_tokens[pos].is_special
        ]
        priorities = {
            pos: self._selection_priority(scored_tokens[pos])
            for pos in unprotected_positions
        }
        ranked_unprotected = sorted(
            unprotected_positions,
            key=lambda pos: (-priorities[pos], pos),
        )

        remaining_budget = clamped_budget - len(protected_set)
        selected_set: Set[int] = set(protected_set)
        selected_set.update(ranked_unprotected[:remaining_budget])

        # Repair orphan subword continuations without ever dropping protected tokens.
        selected_set = self._repair_orphan_subwords(
            scored_tokens=scored_tokens,
            selected_set=selected_set,
            protected_set=protected_set,
            ranked_unprotected=ranked_unprotected,
            target_count=clamped_budget,
        )

        ordered_indices = sorted(selected_set)
        return [scored_tokens[pos] for pos in ordered_indices]

    def _selection_priority(self, token: TokenScore) -> float:
        """Combine token importance with structural bonuses and filler penalties."""
        if token.is_special:
            return float("-inf")

        priority = token.importance_score
        if token.index == 0:
            priority += self.anchor_bonus
        if token.is_sentence_end:
            priority += self.sentence_end_bonus
        if token.is_filler:
            priority -= self.filler_penalty
        return priority

    @staticmethod
    def _repair_orphan_subwords(
        scored_tokens: List[TokenScore],
        selected_set: Set[int],
        protected_set: Set[int],
        ranked_unprotected: List[int],
        target_count: int,
    ) -> Set[int]:
        """
        Avoid keeping a mid-word BPE continuation if its preceding token was dropped.

        Protected tokens are never dropped during repair. Freed slots are filled
        with the highest-ranked valid unprotected tokens up to `target_count`.
        """
        valid_selected: Set[int] = set()
        for pos in sorted(selected_set):
            tok = scored_tokens[pos]
            if pos in protected_set or tok.starts_word or (pos - 1) in valid_selected:
                valid_selected.add(pos)

        if len(valid_selected) < target_count:
            for pos in ranked_unprotected:
                if len(valid_selected) >= target_count:
                    break
                if pos in valid_selected:
                    continue
                tok = scored_tokens[pos]
                if tok.starts_word or (pos - 1) in valid_selected:
                    valid_selected.add(pos)

        return valid_selected
