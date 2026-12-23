"""LLMLingua Algorithm 2: Iterative Token-level Prompt Compression (ITPC).

Implements Section 4.2 (Equations 4-7, Algorithm 2) of:
    Jiang et al. (2023), "LLMLingua: Compressing Prompts for Accelerated Inference
    of Large Language Models" (arXiv:2310.05736v2).

Divides the prompt x' = (x^ins, x^D, x^que) from BudgetController into segments
S = {s_1, s_2, ..., s_m} (default segment_size = 100 tokens, snapped to whole-word
boundaries so no word is ever split across segments).

For each segment s_j:
    1. Eq. (5): Estimate conditional probabilities p(s_{j,i} | s_{j,<i}, \\tilde{s}_{<j})
       conditioned on the already-compressed prefix \\tilde{s}_{<j}.
    2. Eq. (6): Compute dynamic perplexity threshold gamma_j from the segment's
       perplexity distribution and target rate tau_{s_j}.
    3. Eq. (7): Retain atomic whole-word units with perplexity > gamma_j
       (plus force-kept protected units) and append them to \\tilde{s}_{<j}.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from prompt_compressor.compression.budget_controller import (
    BudgetAllocation,
    ComponentSegment,
)
from prompt_compressor.compression.token_selector import TokenSelector
from prompt_compressor.compression.word_units import (
    find_word_boundary_positions,
    group_tokens_into_units,
)
from prompt_compressor.scoring.token_scorer import TokenScore, TokenScorer
from prompt_compressor.tokenizer.tokenization import PromptTokenizer


@dataclass(frozen=True)
class SegmentCompressionStats:
    """Diagnostics for a single ITPC segment s_j."""

    segment_index: int
    component_kind: str
    original_tokens: int
    kept_tokens: int
    target_rate: float
    threshold_gamma: float


@dataclass(frozen=True)
class ITPCResult:
    """Combined output of Algorithm 2 (ITPC)."""

    selected_components: List[Tuple[ComponentSegment, List[TokenScore]]]
    segment_stats: List[SegmentCompressionStats]
    protected_token_count: int

    def to_metadata(self) -> Dict[str, object]:
        return {
            "segment_count": len(self.segment_stats),
            "segments": [
                {
                    "index": s.segment_index,
                    "kind": s.component_kind,
                    "original_tokens": s.original_tokens,
                    "kept_tokens": s.kept_tokens,
                    "target_rate": round(s.target_rate, 4),
                    "threshold_gamma": (
                        round(s.threshold_gamma, 4)
                        if s.threshold_gamma != float("inf")
                        else "inf"
                    ),
                }
                for s in self.segment_stats
            ],
        }


def _split_into_segments(
    token_ids: List[int],
    tokens: List[str],
    decoded_pieces: List[str],
    segment_size: int,
) -> List[Tuple[List[int], List[str]]]:
    """
    Split a component's tokens into contiguous segments of ~`segment_size` tokens,
    snapping every boundary to a whole-word boundary so words are never cut in half.
    """
    n = len(token_ids)
    if n == 0:
        return []
    if n <= segment_size:
        return [(token_ids, tokens)]

    boundaries = find_word_boundary_positions(decoded_pieces)
    segments: List[Tuple[List[int], List[str]]] = []
    seg_start = 0

    while seg_start < n:
        ideal_end = seg_start + segment_size
        if ideal_end >= n:
            segments.append((token_ids[seg_start:n], tokens[seg_start:n]))
            break

        # Choose the last safe word boundary at or before ideal_end; if none
        # strictly after seg_start exists (e.g. giant single identifier), take the next.
        candidates_le = [b for b in boundaries if seg_start < b <= ideal_end]
        if candidates_le:
            seg_end = candidates_le[-1]
        else:
            candidates_gt = [b for b in boundaries if b > ideal_end]
            seg_end = candidates_gt[0] if candidates_gt else n

        segments.append((token_ids[seg_start:seg_end], tokens[seg_start:seg_end]))
        seg_start = seg_end

    return segments


class IterativeTokenCompressor:
    """
    LLMLingua Algorithm 2 (ITPC) using whole-word atomic units.

    Paper default (Section 5.1): segment_size = 100 tokens.
    """

    def __init__(
        self,
        scorer: TokenScorer,
        tokenizer: PromptTokenizer,
        selector: TokenSelector,
        segment_size: int = 100,
    ) -> None:
        if segment_size < 1:
            raise ValueError(f"segment_size must be >= 1, got {segment_size}.")
        self.scorer = scorer
        self.tokenizer = tokenizer
        self.selector = selector
        self.segment_size = int(segment_size)

    def compress(
        self,
        allocation: BudgetAllocation,
        use_windowed_scoring: bool = True,
        window_size: int = 3,
    ) -> ITPCResult:
        """
        Execute Algorithm 2 across the component segments returned by BudgetController.

        Maintains the compressed prefix \\tilde{s}_{<j} across segments so every
        subsequent segment's conditional probabilities p(s_j | \\tilde{s}_{<j}) reflect
        the actual compressed context (Eq. 5).
        """
        compressed_prefix_ids: List[int] = []
        selected_components: List[Tuple[ComponentSegment, List[TokenScore]]] = []
        segment_stats: List[SegmentCompressionStats] = []
        total_protected = 0
        seg_counter = 0
        global_offset = 0

        newline_ids = self.tokenizer.tokenize("\n").token_ids

        for comp_idx, component in enumerate(allocation.components):
            tok_result = self.tokenizer.tokenize(component.text)
            if tok_result.token_count == 0:
                continue

            decoded_pieces = [
                self.tokenizer.decode_single_token(tid) for tid in tok_result.token_ids
            ]
            raw_segments = _split_into_segments(
                token_ids=tok_result.token_ids,
                tokens=tok_result.tokens,
                decoded_pieces=decoded_pieces,
                segment_size=self.segment_size,
            )

            # Separate adjacent structured components with a newline in the
            # conditioning prefix so GPT-2 sees realistic block boundaries.
            if comp_idx > 0 and compressed_prefix_ids and newline_ids:
                compressed_prefix_ids.extend(newline_ids)

            comp_selected_tokens: List[TokenScore] = []

            for seg_ids, seg_tokens in raw_segments:
                seg_len = len(seg_ids)
                if component.target_rate >= 1.0:
                    scored = self.scorer.score_segment(
                        prefix_token_ids=compressed_prefix_ids,
                        segment_token_ids=seg_ids,
                        segment_tokens=seg_tokens,
                        use_windowed_scoring=use_windowed_scoring,
                        window_size=window_size,
                        index_offset=global_offset,
                    )
                    kept_tokens = list(scored)
                    gamma = 0.0
                elif component.target_rate <= 0.0:
                    scored = self.scorer.score_segment(
                        prefix_token_ids=compressed_prefix_ids,
                        segment_token_ids=seg_ids,
                        segment_tokens=seg_tokens,
                        use_windowed_scoring=use_windowed_scoring,
                        window_size=window_size,
                        index_offset=global_offset,
                    )
                    units = group_tokens_into_units(scored)
                    kept_units = [u for u in units if u.is_protected and not u.is_special]
                    kept_tokens = [tok for u in kept_units for tok in u.tokens]
                    gamma = float("inf")
                else:
                    # Step 4 — Eq. (5): Conditional probabilities given compressed prefix.
                    scored = self.scorer.score_segment(
                        prefix_token_ids=compressed_prefix_ids,
                        segment_token_ids=seg_ids,
                        segment_tokens=seg_tokens,
                        use_windowed_scoring=use_windowed_scoring,
                        window_size=window_size,
                        index_offset=global_offset,
                    )
                    # Group into atomic whole-word units so no word loses characters.
                    units = group_tokens_into_units(scored)
                    target_count = max(1, min(seg_len, round(seg_len * component.target_rate)))

                    # Steps 5-6 — Eq. (6) & Eq. (7): Dynamic threshold gamma_j & selection.
                    kept_units, gamma = self.selector.select_units_with_threshold(
                        units=units,
                        target_count=target_count,
                        use_perplexity=True,
                    )
                    kept_tokens = [tok for u in kept_units for tok in u.tokens]
                    kept_tokens.sort(key=lambda t: t.index)

                # Update compressed prefix \tilde{s}_{<j} for the next segment!
                kept_ids = [t.token_id for t in kept_tokens]
                compressed_prefix_ids.extend(kept_ids)
                comp_selected_tokens.extend(kept_tokens)
                total_protected += sum(1 for t in kept_tokens if t.is_protected)

                segment_stats.append(
                    SegmentCompressionStats(
                        segment_index=seg_counter,
                        component_kind=component.kind,
                        original_tokens=seg_len,
                        kept_tokens=len(kept_tokens),
                        target_rate=component.target_rate,
                        threshold_gamma=gamma,
                    )
                )
                seg_counter += 1
                global_offset += seg_len

            selected_components.append((component, comp_selected_tokens))

        return ITPCResult(
            selected_components=selected_components,
            segment_stats=segment_stats,
            protected_token_count=total_protected,
        )
