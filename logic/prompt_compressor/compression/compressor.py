"""Main PromptCompressor orchestration class implementing LLMLingua (arXiv:2310.05736v2)."""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Sequence

from prompt_compressor.compression.budget_controller import (
    BudgetController,
    parse_prompt_components,
)
from prompt_compressor.compression.itpc import IterativeTokenCompressor
from prompt_compressor.compression.sentence_budget import SentenceBudgetAllocator
from prompt_compressor.compression.token_selector import TokenSelector
from prompt_compressor.models.language_model import LanguageModelManager
from prompt_compressor.scoring.token_scorer import TokenScore, TokenScorer
from prompt_compressor.tokenizer.tokenization import PromptTokenizer
from prompt_compressor.utils.metrics import compute_compression_metrics

_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([.,!?;:])")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_CLOSING_PUNCT_CHARS = frozenset(".,!?;:)]}\"'”’")
_OPENING_PUNCT_CHARS = frozenset("([{\"'“‘")
_VALID_MODES = {"llmlingua", "sentence_aware", "flat"}


class PromptCompressor:
    """
    Token-level prompt compression engine implementing LLMLingua (arXiv:2310.05736v2)
    with atomic whole-word preservation so characters are never removed from inside words.

    Modes:
        - "llmlingua" (default): Algorithm 1 (Budget Controller: Eq. 2 & 3,
          perplexity-ranked demonstration selection with k=2, tau_ins=0.85, tau_que=0.9)
          followed by Algorithm 2 (ITPC: Eq. 4-7, segment-conditioned perplexity
          scoring over 100-token segments with dynamic threshold gamma_j).
        - "sentence_aware": sentence-level importance budget allocation + whole-word selection.
        - "flat": global whole-word selection across the entire prompt.
    """

    def __init__(
        self,
        model_name: str = "gpt2",
        device: Optional[str] = None,
        selector: Optional[TokenSelector] = None,
        budget_allocator: Optional[SentenceBudgetAllocator] = None,
        granular_control_k: float = 2.0,
        tau_ins: float = 0.85,
        tau_que: float = 0.90,
        segment_size: int = 100,
    ) -> None:
        self.model_name = model_name
        self.tokenizer = PromptTokenizer(model_name=model_name)
        self.model_manager = LanguageModelManager(model_name=model_name, device=device)
        self.scorer = TokenScorer(
            model_manager=self.model_manager,
            tokenizer=self.tokenizer,
        )
        self.selector = selector or TokenSelector(preserve_whole_words=True)
        self.budget_allocator = budget_allocator or SentenceBudgetAllocator()
        self.granular_control_k = granular_control_k
        self.tau_ins = tau_ins
        self.tau_que = tau_que
        self.segment_size = segment_size

    @property
    def device(self) -> str:
        """Return the active compute device ('cpu' or 'cuda')."""
        return str(self.model_manager.device)

    def compress(
        self,
        text: str = "",
        compression_ratio: float = 0.5,
        mode: str = "llmlingua",
        use_windowed_scoring: bool = True,
        window_size: int = 3,
        iterative: bool = False,
        max_iterations: int = 3,
        instruction: Optional[str] = None,
        demonstrations: Optional[Sequence[str]] = None,
        question: Optional[str] = None,
        granular_control_k: Optional[float] = None,
        tau_ins: Optional[float] = None,
        tau_que: Optional[float] = None,
        segment_size: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Compress an input prompt to a target fraction (tau) of its original tokens.

        Args:
            text: Input prompt text (used when explicit components are not provided).
            compression_ratio: Target fraction of tokens to retain, tau in (0.0, 1.0].
            mode: "llmlingua" (default), "sentence_aware", or "flat".
            use_windowed_scoring: If True, smooth each token's raw surprisal over
                a neighborhood window before ranking.
            window_size: Size of the smoothing window (default: 3).
            iterative: If True, compress in multiple progressive passes,
                re-tokenizing and re-scoring the reduced text after each pass.
            max_iterations: Maximum number of refinement passes when `iterative=True`.
            instruction: Optional explicit instruction component x^ins (LLMLingua).
            demonstrations: Optional explicit list of demonstrations x^dems (LLMLingua).
            question: Optional explicit question component x^que (LLMLingua).
            granular_control_k: Override default k=2.0 from paper Section 5.1.
            tau_ins: Override default tau_ins=0.85 from paper Section 5.1.
            tau_que: Override default tau_que=0.90 from paper Section 5.1.
            segment_size: Override default ITPC segment_size=100 from paper Section 5.1.

        Returns:
            Dictionary containing all standard metrics plus `algorithm_details`.
        """
        start_time = time.perf_counter()

        if not isinstance(text, str):
            raise TypeError(f"Expected 'text' to be a str, got {type(text).__name__}.")
        if mode not in _VALID_MODES:
            raise ValueError(
                f"Invalid mode '{mode}'. Expected one of {sorted(_VALID_MODES)}."
            )
        if (
            isinstance(max_iterations, bool)
            or not isinstance(max_iterations, int)
            or max_iterations < 1
        ):
            raise ValueError(
                f"max_iterations must be an integer >= 1, got {max_iterations}."
            )

        self.selector.validate_compression_ratio(compression_ratio)

        # Build combined original text if caller supplied explicit structured components.
        has_explicit_components = (
            instruction is not None or demonstrations is not None or question is not None
        )
        if has_explicit_components and not text.strip():
            parts = []
            if instruction and instruction.strip():
                parts.append(instruction.strip())
            for demo in (demonstrations or []):
                if demo and demo.strip():
                    parts.append(demo.strip())
            if question and question.strip():
                parts.append(question.strip())
            effective_text = "\n".join(parts)
        else:
            effective_text = text

        tokenization = self.tokenizer.tokenize(effective_text)
        original_tokens = tokenization.token_count

        if original_tokens == 0:
            elapsed = time.perf_counter() - start_time
            return compute_compression_metrics(
                original_text=effective_text,
                compressed_text="",
                original_tokens=0,
                compressed_tokens=0,
                target_compression_ratio=compression_ratio,
                processing_time_seconds=elapsed,
                mode=mode,
                protected_token_count=0,
                iterations_run=1,
            )

        if original_tokens == 1 or compression_ratio == 1.0:
            elapsed = time.perf_counter() - start_time
            compressed_text = effective_text.strip()
            compressed_tokens = self.tokenizer.count_tokens(compressed_text)
            scored = self.scorer.score(
                tokenization,
                use_windowed_scoring=use_windowed_scoring,
                window_size=window_size,
            )
            protected_count = sum(1 for tok in scored if tok.is_protected)
            return compute_compression_metrics(
                original_text=effective_text,
                compressed_text=compressed_text,
                original_tokens=original_tokens,
                compressed_tokens=compressed_tokens,
                target_compression_ratio=compression_ratio,
                processing_time_seconds=elapsed,
                mode=mode,
                protected_token_count=protected_count,
                iterations_run=1,
            )

        algorithm_details: Optional[Dict[str, Any]] = None

        if mode == "llmlingua":
            compressed_text, protected_count, iterations_run, algorithm_details = (
                self._compress_llmlingua(
                    text=effective_text,
                    compression_ratio=compression_ratio,
                    use_windowed_scoring=use_windowed_scoring,
                    window_size=window_size,
                    iterative=iterative,
                    max_iterations=max_iterations,
                    instruction=instruction,
                    demonstrations=demonstrations,
                    question=question,
                    granular_control_k=(
                        self.granular_control_k
                        if granular_control_k is None
                        else granular_control_k
                    ),
                    tau_ins=self.tau_ins if tau_ins is None else tau_ins,
                    tau_que=self.tau_que if tau_que is None else tau_que,
                    segment_size=self.segment_size if segment_size is None else segment_size,
                )
            )
            compressed_tokens = self.tokenizer.count_tokens(compressed_text)
            # In rare cases (e.g., all words protected), ensure output never exceeds
            # original token count due to added formatting newlines.
            if compressed_tokens > original_tokens:
                compressed_text = self._reconstruct_text(tokenization.token_ids)
                compressed_tokens = self.tokenizer.count_tokens(compressed_text)
        else:
            compressed_text, compressed_tokens, protected_count, iterations_run = (
                self._compress_legacy(
                    tokenization=tokenization,
                    text=effective_text,
                    compression_ratio=compression_ratio,
                    mode=mode,
                    use_windowed_scoring=use_windowed_scoring,
                    window_size=window_size,
                    iterative=iterative,
                    max_iterations=max_iterations,
                )
            )

        elapsed = time.perf_counter() - start_time
        return compute_compression_metrics(
            original_text=effective_text,
            compressed_text=compressed_text,
            original_tokens=original_tokens,
            compressed_tokens=compressed_tokens,
            target_compression_ratio=compression_ratio,
            processing_time_seconds=elapsed,
            mode=mode,
            protected_token_count=protected_count,
            iterations_run=iterations_run,
            algorithm_details=algorithm_details,
        )

    def _compress_llmlingua(
        self,
        text: str,
        compression_ratio: float,
        use_windowed_scoring: bool,
        window_size: int,
        iterative: bool,
        max_iterations: int,
        instruction: Optional[str],
        demonstrations: Optional[Sequence[str]],
        question: Optional[str],
        granular_control_k: float,
        tau_ins: float,
        tau_que: float,
        segment_size: int,
    ) -> tuple[str, int, int, Dict[str, Any]]:
        """Run exact LLMLingua Algorithm 1 (Budget Controller) + Algorithm 2 (ITPC)."""
        controller = BudgetController(
            model_manager=self.model_manager,
            tokenizer=self.tokenizer,
            granular_control_k=granular_control_k,
            tau_ins=tau_ins,
            tau_que=tau_que,
        )
        itpc = IterativeTokenCompressor(
            scorer=self.scorer,
            tokenizer=self.tokenizer,
            selector=self.selector,
            segment_size=segment_size,
        )

        components = parse_prompt_components(
            text=text,
            instruction=instruction,
            demonstrations=demonstrations,
            question=question,
        )

        # Single coarse-to-fine LLMLingua pass (Algorithm 1 -> Algorithm 2).
        allocation = controller.allocate(components=components, tau=compression_ratio)
        itpc_result = itpc.compress(
            allocation=allocation,
            use_windowed_scoring=use_windowed_scoring,
            window_size=window_size,
        )
        compressed_text = self._reconstruct_components(itpc_result.selected_components)
        protected_count = itpc_result.protected_token_count
        details: Dict[str, Any] = {
            "budget_controller": allocation.to_metadata(),
            "itpc": itpc_result.to_metadata(),
        }

        if not iterative or max_iterations == 1:
            return compressed_text, protected_count, max(1, len(itpc_result.segment_stats)), details

        # Optional multi-pass refinement when caller explicitly sets iterative=True.
        original_tokens = self.tokenizer.count_tokens(text)
        target_tokens = max(1, min(original_tokens, round(original_tokens * compression_ratio)))
        iterations_run = 1
        current_text = compressed_text
        current_count = self.tokenizer.count_tokens(current_text)

        while iterations_run < max_iterations and current_count > target_tokens:
            step_ratio = max(1e-6, min(1.0, target_tokens / current_count))
            tok = self.tokenizer.tokenize(current_text)
            scored = self.scorer.score(
                tok,
                use_windowed_scoring=use_windowed_scoring,
                window_size=window_size,
            )
            selected = self.selector.select(scored, compression_ratio=step_ratio)
            candidate_text = self._reconstruct_selected_tokens(selected)
            candidate_count = self.tokenizer.count_tokens(candidate_text)
            iterations_run += 1
            if candidate_count >= current_count:
                break
            current_text = candidate_text
            current_count = candidate_count
            protected_count = sum(1 for t in selected if t.is_protected)

        return current_text, protected_count, iterations_run, details

    def _compress_legacy(
        self,
        tokenization,
        text: str,
        compression_ratio: float,
        mode: str,
        use_windowed_scoring: bool,
        window_size: int,
        iterative: bool,
        max_iterations: int,
    ) -> tuple[str, int, int, int]:
        """Run sentence_aware or flat mode (both with atomic whole-word protection)."""
        original_tokens = tokenization.token_count
        target_token_count = max(
            1, min(original_tokens, round(original_tokens * compression_ratio))
        )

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
            compressed_text = self._reconstruct_selected_tokens(selected_tokens)
            compressed_tokens = self.tokenizer.count_tokens(compressed_text)
            return compressed_text, compressed_tokens, protected_count, 1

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
            candidate_text = self._reconstruct_selected_tokens(selected_tokens)
            candidate_tokenization = self.tokenizer.tokenize(candidate_text)
            iterations_run += 1

            if candidate_tokenization.token_count >= current_count:
                compressed_text = candidate_text
                current_tokenization = candidate_tokenization
                break

            compressed_text = candidate_text
            current_tokenization = candidate_tokenization

            if current_tokenization.token_count <= target_token_count:
                break

        compressed_tokens = current_tokenization.token_count
        return compressed_text, compressed_tokens, protected_count, max(1, iterations_run)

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

    def _reconstruct_components(self, selected_components) -> str:
        """Reconstruct structured LLMLingua components joined cleanly with newlines."""
        rendered: List[str] = []
        for _, tokens in selected_components:
            if not tokens:
                continue
            chunk = self._reconstruct_selected_tokens(tokens)
            if chunk:
                rendered.append(chunk)
        joined = "\n".join(rendered)
        return _MULTI_NEWLINE_RE.sub("\n\n", joined).strip()

    def _reconstruct_selected_tokens(self, selected_tokens: List[TokenScore]) -> str:
        """
        Reconstruct selected tokens into clean text while ensuring dropped
        whitespace/newline tokens never glue two separate words together
        (e.g. 'students?The' -> 'students? The').
        """
        if not selected_tokens:
            return ""

        pieces: List[str] = []
        for i, tok in enumerate(selected_tokens):
            curr_text = tok.decoded_text
            if i > 0 and tok.index > selected_tokens[i - 1].index + 1:
                prev_text = selected_tokens[i - 1].decoded_text
                prev_ends_ws = not prev_text or prev_text[-1].isspace()
                curr_starts_ws = not curr_text or curr_text[0].isspace()
                prev_last_ch = prev_text.rstrip()[-1] if prev_text.strip() else ""
                curr_first_ch = curr_text.lstrip()[0] if curr_text.strip() else ""
                if (
                    not prev_ends_ws
                    and not curr_starts_ws
                    and curr_first_ch not in _CLOSING_PUNCT_CHARS
                    and prev_last_ch not in _OPENING_PUNCT_CHARS
                ):
                    pieces.append(" ")
            pieces.append(curr_text)

        raw_text = "".join(pieces)
        cleaned = _MULTI_SPACE_RE.sub(" ", raw_text)
        cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
        cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
        return cleaned.strip()

    def _reconstruct_text(self, token_ids: list[int]) -> str:
        """
        Decode selected token IDs into clean, readable text.

        Normalizes accidental double spaces or stray spaces before punctuation
        introduced when intermediate whole-word units are removed.
        """
        if not token_ids:
            return ""

        raw_text = self.tokenizer.decode(
            token_ids,
            clean_up_tokenization_spaces=False,
        )
        cleaned = _MULTI_SPACE_RE.sub(" ", raw_text)
        cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
        cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
        return cleaned.strip()
