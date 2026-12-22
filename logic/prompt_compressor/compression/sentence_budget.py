"""Sentence-level budget allocation inspired by LLMLingua coarse-to-fine compression."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

from prompt_compressor.compression.token_selector import TokenSelector
from prompt_compressor.scoring.token_scorer import TokenScore


@dataclass(frozen=True)
class SentenceSpan:
    """A single sentence along with its coarse importance and allocated budget."""

    tokens: List[TokenScore]
    importance: float
    allocated_budget: int
    allocated_ratio: float


def split_into_sentences(scored_tokens: Sequence[TokenScore]) -> List[List[TokenScore]]:
    """
    Split scored tokens into contiguous sentence groups.

    Uses sentence-ending punctuation ('.', '!', '?') and blank-line breaks while
    avoiding false splits inside decimals (e.g. '3.14'), version strings ('v2.0'),
    or dotted code identifiers (e.g. 'os.path').
    """
    if not scored_tokens:
        return []

    sentences: List[List[TokenScore]] = []
    current: List[TokenScore] = []
    total = len(scored_tokens)

    for pos, tok in enumerate(scored_tokens):
        current.append(tok)

        is_last = pos == total - 1
        if is_last:
            break

        next_tok = scored_tokens[pos + 1]
        next_starts_with_ws = next_tok.is_whitespace or next_tok.decoded_text.startswith(
            (" ", "\n", "\t")
        )

        ends_on_punct = tok.is_sentence_end and next_starts_with_ws
        # Also break on paragraph breaks (double newlines).
        ends_on_blank_line = "\n\n" in tok.decoded_text

        if (ends_on_punct or ends_on_blank_line) and any(
            not t.is_whitespace for t in current
        ):
            # Keep any immediately following pure-whitespace separator with this sentence
            # only if it's not a content token (handled cleanly during reconstruction).
            sentences.append(current)
            current = []

    if current:
        if sentences and all(t.is_whitespace for t in current):
            sentences[-1].extend(current)
        else:
            sentences.append(current)

    return sentences


def _sentence_importance(tokens: Sequence[TokenScore]) -> float:
    """
    Compute a coarse importance score for a sentence.

    Uses the mean raw surprisal across non-filler tokens with prior context
    (excluding pure whitespace and special tokens). Falls back to mean
    importance_score when no such tokens exist.
    """
    valid_surprisals = [
        tok.surprisal
        for tok in tokens
        if tok.has_prior_context
        and not tok.is_whitespace
        and not tok.is_special
        and not tok.is_filler
    ]
    if valid_surprisals:
        return max(sum(valid_surprisals) / len(valid_surprisals), 0.01)

    fallback = [
        tok.importance_score
        for tok in tokens
        if not tok.is_whitespace and not tok.is_special
    ]
    if fallback:
        return max(sum(fallback) / len(fallback), 0.01)

    return 0.01


def _distribute_integer_budgets(
    lengths: Sequence[int],
    weights: Sequence[float],
    global_target: int,
) -> List[int]:
    """
    Distribute `global_target` tokens across sentences proportionally to `weights`,
    clamping each sentence to [min_b, length_i] via iterative water-filling and
    rounding with the largest-remainder method so sum(budgets) == global_target.
    """
    n = len(lengths)
    if n == 0:
        return []

    total_len = sum(lengths)
    target = max(0, min(total_len, global_target))
    if target == total_len:
        return list(lengths)
    if target == 0:
        return [0] * n

    budgets: List[float] = [0.0] * n
    fixed = [False] * n
    remaining_target = float(target)

    # Iteratively clamp any sentence whose proportional allocation exceeds its length.
    while True:
        unfixed_indices = [i for i in range(n) if not fixed[i]]
        if not unfixed_indices:
            break

        weight_sum = sum(weights[i] for i in unfixed_indices)
        if weight_sum <= 0.0:
            # Fall back to proportional to sentence length.
            weight_sum = float(sum(lengths[i] for i in unfixed_indices))
            local_weights = {i: float(lengths[i]) for i in unfixed_indices}
        else:
            local_weights = {i: weights[i] for i in unfixed_indices}

        clamped_any = False
        for i in unfixed_indices:
            share = remaining_target * (local_weights[i] / weight_sum)
            if share >= lengths[i]:
                budgets[i] = float(lengths[i])
                fixed[i] = True
                remaining_target -= budgets[i]
                clamped_any = True
            else:
                budgets[i] = share

        if not clamped_any:
            break

    # Floor and assign leftover tokens using largest fractional remainder.
    int_budgets = [int(b) for b in budgets]
    remainder = target - sum(int_budgets)
    if remainder > 0:
        candidates = sorted(
            (i for i in range(n) if int_budgets[i] < lengths[i]),
            key=lambda i: (-(budgets[i] - int_budgets[i]), -weights[i], i),
        )
        for i in candidates[:remainder]:
            int_budgets[i] += 1

    return int_budgets


class SentenceBudgetAllocator:
    """
    Allocates per-sentence token budgets based on coarse sentence importance,
    then delegates fine-grained selection within each sentence to TokenSelector.
    """

    def __init__(
        self,
        importance_exponent: float = 1.0,
        min_multiplier: float = 0.4,
        max_multiplier: float = 1.8,
    ) -> None:
        self.importance_exponent = importance_exponent
        self.min_multiplier = min_multiplier
        self.max_multiplier = max_multiplier

    def allocate(
        self,
        scored_tokens: List[TokenScore],
        compression_ratio: float,
    ) -> List[SentenceSpan]:
        """
        Split tokens into sentences and allocate each sentence a target token budget
        while respecting the global `compression_ratio`.
        """
        TokenSelector.validate_compression_ratio(compression_ratio)

        total_tokens = len(scored_tokens)
        if total_tokens == 0:
            return []

        sentences = split_into_sentences(scored_tokens)
        global_target = max(1, min(total_tokens, round(total_tokens * compression_ratio)))

        if len(sentences) == 1:
            imp = _sentence_importance(sentences[0])
            return [
                SentenceSpan(
                    tokens=sentences[0],
                    importance=imp,
                    allocated_budget=global_target,
                    allocated_ratio=global_target / len(sentences[0]),
                )
            ]

        lengths = [len(sent) for sent in sentences]
        importances = [_sentence_importance(sent) for sent in sentences]
        weighted_mean_imp = (
            sum(imp * length for imp, length in zip(importances, lengths)) / total_tokens
        )
        mean_imp = max(weighted_mean_imp, 0.01)

        # Higher-importance sentences receive a larger multiplier (less compression);
        # lower-importance / redundant sentences receive a smaller multiplier.
        weights: List[float] = []
        for length, imp in zip(lengths, importances):
            relative = (imp / mean_imp) ** self.importance_exponent
            clamped_mult = max(self.min_multiplier, min(self.max_multiplier, relative))
            weights.append(length * clamped_mult)

        budgets = _distribute_integer_budgets(
            lengths=lengths,
            weights=weights,
            global_target=global_target,
        )

        # When global budget can afford at least 1 token per sentence, ensure no
        # sentence is completely dropped by borrowing from the largest donor sentence.
        if global_target >= len(sentences):
            for idx in range(len(budgets)):
                if budgets[idx] == 0 and lengths[idx] > 0:
                    donor = max(range(len(budgets)), key=lambda j: budgets[j])
                    if budgets[donor] > 1:
                        budgets[donor] -= 1
                        budgets[idx] = 1

        spans: List[SentenceSpan] = []
        for sent, imp, budget in zip(sentences, importances, budgets):
            ratio = budget / len(sent) if sent else 0.0
            spans.append(
                SentenceSpan(
                    tokens=sent,
                    importance=imp,
                    allocated_budget=budget,
                    allocated_ratio=ratio,
                )
            )
        return spans

    def select(
        self,
        scored_tokens: List[TokenScore],
        compression_ratio: float,
        selector: TokenSelector,
    ) -> List[TokenScore]:
        """
        Allocate per-sentence budgets and select tokens within each sentence.

        Returns all selected tokens sorted in their original ascending order.
        """
        spans = self.allocate(scored_tokens, compression_ratio)
        if not spans:
            return []

        selected: List[TokenScore] = []
        for span in spans:
            if span.allocated_budget == 0:
                # Still honor protected tokens inside a zero-budget sentence.
                protected_only = [
                    tok for tok in span.tokens if tok.is_protected and not tok.is_special
                ]
                selected.extend(protected_only)
                continue
            selected.extend(
                selector.select_with_budget(
                    scored_tokens=span.tokens,
                    target_count=span.allocated_budget,
                )
            )

        selected.sort(key=lambda tok: tok.index)
        return selected
