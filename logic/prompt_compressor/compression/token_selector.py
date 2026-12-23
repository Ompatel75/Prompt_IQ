"""Token and atomic whole-word selection strategies for budget-constrained compression."""

from __future__ import annotations

import math
from typing import List, Sequence, Set, Tuple

from prompt_compressor.compression.word_units import WordUnit, group_tokens_into_units
from prompt_compressor.scoring.token_scorer import TokenScore


class TokenSelector:
    """
    Selects a subset of tokens to meet a target compression ratio while
    preserving whole words (never truncating characters from inside a word),
    protected tokens, original token order, and basic sentence structure.
    """

    def __init__(
        self,
        anchor_bonus: float = 2.0,
        sentence_end_bonus: float = 1.5,
        filler_penalty: float = 100.0,
        preserve_whole_words: bool = True,
    ) -> None:
        self.anchor_bonus = anchor_bonus
        self.sentence_end_bonus = sentence_end_bonus
        self.filler_penalty = filler_penalty
        self.preserve_whole_words = preserve_whole_words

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
        Select tokens up to the target budget while preserving whole words and order.

        Protected units are always kept regardless of their surprisal/PPL rank.
        Remaining budget is filled with the highest-priority unprotected units,
        while filler/hedge words are pushed to the back so they are dropped first.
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

        When `preserve_whole_words=True` (default), BPE subwords of the same word
        are kept or dropped atomically so no word loses characters mid-word.
        If protected units alone exceed `target_count`, all protected units are
        still retained (never exceeding `len(scored_tokens)`).
        """
        total_tokens = len(scored_tokens)
        if total_tokens == 0:
            return []

        clamped_budget = max(0, min(total_tokens, target_count))
        if clamped_budget >= total_tokens:
            return list(scored_tokens)

        if self.preserve_whole_words:
            units = group_tokens_into_units(scored_tokens)
            selected_units, _ = self.select_units_with_threshold(
                units=units,
                target_count=clamped_budget,
                use_perplexity=False,
            )
            tokens: List[TokenScore] = []
            for unit in selected_units:
                tokens.extend(unit.tokens)
            tokens.sort(key=lambda tok: tok.index)
            return tokens

        # Legacy subword-level path (only when preserve_whole_words=False).
        return self._select_subwords_with_budget(scored_tokens, clamped_budget)

    def select_units_with_threshold(
        self,
        units: Sequence[WordUnit],
        target_count: int,
        use_perplexity: bool = True,
    ) -> Tuple[List[WordUnit], float]:
        """
        Select atomic WordUnits targeting `target_count` tokens and return the
        dynamic threshold gamma_j matching LLMLingua Eq. (7):

            \\tilde{s}_j = { u in s_j | score(u) > gamma_j }

        Protected units are always kept. Filler units are penalized so they are
        dropped first whenever budget is constrained.

        Returns:
            (selected_units_in_original_order, threshold_gamma)
        """
        if not units:
            return [], 0.0

        total_tokens = sum(u.token_count for u in units)
        clamped_budget = max(0, min(total_tokens, target_count))
        if clamped_budget >= total_tokens:
            return list(units), 0.0

        protected_indices: Set[int] = {
            idx for idx, u in enumerate(units) if u.is_protected and not u.is_special
        }
        protected_token_sum = sum(units[idx].token_count for idx in protected_indices)

        if protected_token_sum >= clamped_budget:
            ordered = sorted(protected_indices)
            return [units[idx] for idx in ordered], float("inf")

        unprotected_indices = [
            idx
            for idx, u in enumerate(units)
            if idx not in protected_indices and not u.is_special and not u.is_whitespace
        ]

        def _unit_score(u: WordUnit) -> float:
            if use_perplexity:
                # Use importance_score (which reflects raw or smoothed surprisal)
                # converted into perplexity scale exp(s), matching Eq. (5)-(7).
                base = math.exp(min(max(u.importance_score, 0.0), 50.0))
                if u.is_filler:
                    return base * 0.01 - self.filler_penalty
                if u.is_anchor:
                    base += math.exp(min(self.anchor_bonus, 4.0))
                if u.is_sentence_end:
                    base += math.exp(min(self.sentence_end_bonus, 3.0))
                return base
            priority = u.importance_score
            if u.is_anchor:
                priority += self.anchor_bonus
            if u.is_sentence_end:
                priority += self.sentence_end_bonus
            if u.is_filler:
                priority -= self.filler_penalty
            return priority

        scored_map = {idx: _unit_score(units[idx]) for idx in unprotected_indices}
        ranked = sorted(
            unprotected_indices,
            key=lambda idx: (-scored_map[idx], units[idx].unit_index),
        )

        selected_indices: Set[int] = set(protected_indices)
        used_tokens = protected_token_sum
        last_kept_score: float = 0.0
        first_dropped_score: float | None = None

        for idx in ranked:
            unit = units[idx]
            if unit.is_filler:
                # Don't spend tight budget slots on filler/hedge words if content
                # already filled or nearly filled the budget.
                if first_dropped_score is None:
                    first_dropped_score = scored_map[idx]
                continue
            if used_tokens + unit.token_count <= clamped_budget:
                selected_indices.add(idx)
                used_tokens += unit.token_count
                last_kept_score = scored_map[idx]
            else:
                if first_dropped_score is None:
                    first_dropped_score = scored_map[idx]

        # If budget is STILL under target after skipping fillers and all smaller
        # content words, allow the single best word only if nothing unprotected
        # was kept and the budget is non-zero.
        if used_tokens == 0 and clamped_budget > 0 and ranked:
            selected_indices.add(ranked[0])
            last_kept_score = scored_map[ranked[0]]

        # Compute dynamic threshold gamma_j between lowest kept and highest dropped.
        if first_dropped_score is None:
            gamma = 0.0
        elif used_tokens == protected_token_sum:
            gamma = first_dropped_score
        else:
            gamma = (last_kept_score + first_dropped_score) / 2.0

        ordered_indices = sorted(selected_indices)
        return [units[idx] for idx in ordered_indices], round(gamma, 4)

    def _select_subwords_with_budget(
        self,
        scored_tokens: List[TokenScore],
        clamped_budget: int,
    ) -> List[TokenScore]:
        """Legacy token-level selection path (can truncate subwords)."""
        total_tokens = len(scored_tokens)
        protected_set: Set[int] = {
            pos
            for pos, tok in enumerate(scored_tokens)
            if tok.is_protected and not tok.is_special
        }
        if len(protected_set) >= clamped_budget:
            return [scored_tokens[pos] for pos in sorted(protected_set)]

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
        selected_set = self._repair_orphan_subwords(
            scored_tokens=scored_tokens,
            selected_set=selected_set,
            protected_set=protected_set,
            ranked_unprotected=ranked_unprotected,
            target_count=clamped_budget,
        )
        return [scored_tokens[pos] for pos in sorted(selected_set)]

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
        """Avoid keeping a mid-word BPE continuation if its preceding token was dropped."""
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
