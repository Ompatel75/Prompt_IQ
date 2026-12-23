"""LLMLingua Algorithm 1: Coarse-grained Budget Controller.

Implements Section 4.1 (Equations 2 & 3, Algorithm 1) of:
    Jiang et al. (2023), "LLMLingua: Compressing Prompts for Accelerated Inference
    of Large Language Models" (arXiv:2310.05736v2).

Given a prompt x = (x^ins, x^dems, x^que) and overall target retention rate tau:
    1. Eq. (2):  tau_dems = (tau * L - (tau_ins * L_ins + tau_que * L_que)) / L_dems
    2. Measure perplexity PPL(x^dem_i) of each demonstration via small LM M_s
    3. Rank demonstrations in descending order of perplexity
    4. Select demonstrations into D until adding one more exceeds k * tau_dems * L_dems
    5. Eq. (3):  delta_tau = (k * tau_dems * L_dems - L_D) / (L_ins + L_que)
    6. Assign final per-component ITPC compression rates (Eq. 6).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from prompt_compressor.models.language_model import LanguageModelManager
from prompt_compressor.tokenizer.tokenization import PromptTokenizer

# Patterns to auto-detect structured prompts: Instruction / Demonstrations / Question.
_DEMO_HEADER_RE = re.compile(
    r"(?m)^(?:Demonstration|Example|Demo)\s*\d*\s*:",
    re.IGNORECASE,
)
_INS_HEADER_RE = re.compile(
    r"(?m)^(?:Instruction|System|Task)\s*:",
    re.IGNORECASE,
)
_QUE_HEADER_RE = re.compile(
    r"(?m)^(?:Question|User|Query)\s*:",
    re.IGNORECASE,
)
_QA_BLOCK_RE = re.compile(
    r"(?m)^Q\s*:",
)


@dataclass(frozen=True)
class PromptComponents:
    """Structured prompt representation x = (x^ins, x^dems, x^que)."""

    instruction: str
    demonstrations: List[str]
    question: str
    structured: bool


@dataclass(frozen=True)
class ComponentSegment:
    """A component passed from BudgetController into ITPC (Algorithm 2)."""

    kind: str  # "instruction" | "demonstration" | "question" | "text"
    text: str
    target_rate: float
    source_index: int = 0


@dataclass(frozen=True)
class BudgetAllocation:
    """Result of running Algorithm 1 (Budget Controller)."""

    components: List[ComponentSegment]
    tau: float
    tau_ins: float
    tau_dems: float
    tau_que: float
    delta_tau: float
    eff_tau_ins: float
    eff_tau_dems: float
    eff_tau_que: float
    L_total: int
    L_ins: int
    L_dems: int
    L_que: int
    L_D: int
    granular_control_k: float
    structured: bool
    demo_perplexities: List[float] = field(default_factory=list)
    selected_demo_indices: List[int] = field(default_factory=list)

    def to_metadata(self) -> Dict[str, object]:
        """Serialize allocation details for diagnostics/metrics."""
        return {
            "structured": self.structured,
            "granular_control_k": self.granular_control_k,
            "L_total": self.L_total,
            "L_ins": self.L_ins,
            "L_dems": self.L_dems,
            "L_que": self.L_que,
            "L_D": self.L_D,
            "tau": round(self.tau, 4),
            "tau_ins": round(self.tau_ins, 4),
            "tau_dems": round(self.tau_dems, 4),
            "tau_que": round(self.tau_que, 4),
            "delta_tau": round(self.delta_tau, 4),
            "eff_tau_ins": round(self.eff_tau_ins, 4),
            "eff_tau_dems": round(self.eff_tau_dems, 4),
            "eff_tau_que": round(self.eff_tau_que, 4),
            "demo_perplexities": [round(p, 4) for p in self.demo_perplexities],
            "selected_demo_indices": list(self.selected_demo_indices),
        }


def parse_prompt_components(
    text: str,
    instruction: Optional[str] = None,
    demonstrations: Optional[Sequence[str]] = None,
    question: Optional[str] = None,
) -> PromptComponents:
    """
    Parse a prompt into (instruction, demonstrations, question).

    If any explicit component argument is supplied, those values are used directly.
    Otherwise, attempts to auto-detect LLMLingua-style headers such as
    `Instruction:`, `Demonstration N:` / `Example N:` / repeated `Q:` blocks,
    and a trailing `Question:`. Plain unstructured text returns
    `structured=False`.
    """
    if instruction is not None or demonstrations is not None or question is not None:
        demos = [d.strip() for d in (demonstrations or []) if d and d.strip()]
        return PromptComponents(
            instruction=(instruction or "").strip(),
            demonstrations=demos,
            question=(question or "").strip(),
            structured=bool(demos),
        )

    stripped = text.strip()
    if not stripped:
        return PromptComponents(instruction="", demonstrations=[], question="", structured=False)

    # Case 1: Explicit Demonstration/Example/Demo headers.
    demo_matches = list(_DEMO_HEADER_RE.finditer(stripped))
    if demo_matches:
        prefix = stripped[: demo_matches[0].start()].strip()
        tail_start = demo_matches[-1].start()

        # Check for a trailing Question:/User:/Query: section after the last demo.
        que_after = list(_QUE_HEADER_RE.finditer(stripped[tail_start:]))
        if que_after:
            last_que_pos = tail_start + que_after[-1].start()
            que_text = stripped[last_que_pos:].strip()
            demos_region_end = last_que_pos
        else:
            que_text = ""
            demos_region_end = len(stripped)

        demos: List[str] = []
        for idx, match in enumerate(demo_matches):
            start = match.start()
            end = (
                demo_matches[idx + 1].start()
                if idx + 1 < len(demo_matches)
                else demos_region_end
            )
            block = stripped[start:end].strip()
            if block:
                demos.append(block)

        if demos:
            return PromptComponents(
                instruction=prefix,
                demonstrations=demos,
                question=que_text,
                structured=True,
            )

    # Case 2: Multiple `Q:` blocks (classic GSM8K / BBH few-shot format).
    qa_matches = list(_QA_BLOCK_RE.finditer(stripped))
    if len(qa_matches) >= 2:
        prefix = stripped[: qa_matches[0].start()].strip()
        # Final Q: block is treated as the target question; earlier ones are demos.
        demos = []
        for idx in range(len(qa_matches) - 1):
            block = stripped[qa_matches[idx].start() : qa_matches[idx + 1].start()].strip()
            if block:
                demos.append(block)
        que_text = stripped[qa_matches[-1].start() :].strip()
        if demos:
            return PromptComponents(
                instruction=prefix,
                demonstrations=demos,
                question=que_text,
                structured=True,
            )

    # Case 3: Unstructured prose (single or multiple paragraphs).
    return PromptComponents(
        instruction="",
        demonstrations=[],
        question=stripped,
        structured=False,
    )


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


class BudgetController:
    """
    LLMLingua Algorithm 1 Budget Controller (Section 4.1 of arXiv:2310.05736v2).

    Paper default hyperparameters (Section 5.1):
        - granular_control_k = 2.0
        - tau_ins = 0.85
        - tau_que = 0.90
    """

    def __init__(
        self,
        model_manager: LanguageModelManager,
        tokenizer: PromptTokenizer,
        granular_control_k: float = 2.0,
        tau_ins: float = 0.85,
        tau_que: float = 0.90,
    ) -> None:
        if granular_control_k < 1.0:
            raise ValueError(
                f"granular_control_k must be >= 1.0, got {granular_control_k}."
            )
        if not (0.0 <= tau_ins <= 1.0):
            raise ValueError(f"tau_ins must be in [0.0, 1.0], got {tau_ins}.")
        if not (0.0 <= tau_que <= 1.0):
            raise ValueError(f"tau_que must be in [0.0, 1.0], got {tau_que}.")

        self.model_manager = model_manager
        self.tokenizer = tokenizer
        self.k = float(granular_control_k)
        self.tau_ins = float(tau_ins)
        self.tau_que = float(tau_que)

    def allocate(
        self,
        components: PromptComponents,
        tau: float,
    ) -> BudgetAllocation:
        """
        Execute Algorithm 1 on parsed prompt components for overall rate `tau`.
        """
        ins_text = components.instruction
        que_text = components.question
        demos = components.demonstrations

        L_ins = self.tokenizer.count_tokens(ins_text) if ins_text else 0
        L_que = self.tokenizer.count_tokens(que_text) if que_text else 0
        demo_lengths = [self.tokenizer.count_tokens(d) for d in demos]
        L_dems = sum(demo_lengths)
        L_total = L_ins + L_dems + L_que

        if L_total == 0:
            return BudgetAllocation(
                components=[],
                tau=tau,
                tau_ins=self.tau_ins,
                tau_dems=0.0,
                tau_que=self.tau_que,
                delta_tau=0.0,
                eff_tau_ins=0.0,
                eff_tau_dems=0.0,
                eff_tau_que=0.0,
                L_total=0,
                L_ins=0,
                L_dems=0,
                L_que=0,
                L_D=0,
                granular_control_k=self.k,
                structured=components.structured,
            )

        # Unstructured prompt (no demonstrations): pass whole text with rate tau.
        if not demos or L_dems == 0:
            segments: List[ComponentSegment] = []
            if ins_text:
                segments.append(ComponentSegment(kind="instruction", text=ins_text, target_rate=tau))
            if que_text:
                kind = "question" if ins_text else "text"
                segments.append(ComponentSegment(kind=kind, text=que_text, target_rate=tau))
            return BudgetAllocation(
                components=segments,
                tau=tau,
                tau_ins=tau if L_ins else self.tau_ins,
                tau_dems=0.0,
                tau_que=tau if L_que else self.tau_que,
                delta_tau=0.0,
                eff_tau_ins=tau if L_ins else 0.0,
                eff_tau_dems=0.0,
                eff_tau_que=tau if L_que else 0.0,
                L_total=L_total,
                L_ins=L_ins,
                L_dems=0,
                L_que=L_que,
                L_D=0,
                granular_control_k=self.k,
                structured=False,
            )

        # --- Structured prompt: exact LLMLingua Algorithm 1 ---
        target_total_tokens = tau * L_total
        tau_ins = self.tau_ins
        tau_que = self.tau_que

        # Step 2 — Eq. (2): Derive compression rate for demonstrations.
        ins_que_budget = tau_ins * L_ins + tau_que * L_que
        if ins_que_budget > target_total_tokens and (L_ins + L_que) > 0:
            # Target budget is tighter than default ins+que alone; scale them down
            # proportionally so tau_dems stays >= 0 and total budget stays feasible.
            scale = target_total_tokens / ins_que_budget
            tau_ins *= scale
            tau_que *= scale
            raw_tau_dems = 0.0
        else:
            raw_tau_dems = (target_total_tokens - ins_que_budget) / L_dems
        tau_dems = _clamp01(raw_tau_dems)

        # Step 3 — Calculate perplexity of each demonstration via small LM M_s.
        demo_ppls: List[float] = []
        for demo in demos:
            demo_ids = self.tokenizer.tokenize(demo).token_ids
            ppl = self.model_manager.compute_perplexity(demo_ids)
            demo_ppls.append(ppl)

        # Step 4 — Rank demonstrations in descending order of perplexity.
        ranked_indices = sorted(
            range(len(demos)),
            key=lambda idx: (-demo_ppls[idx], idx),
        )

        # Steps 5-11 — Greedily select demonstrations up to k * tau_dems * L_dems.
        demo_cap = self.k * tau_dems * L_dems
        selected_set: List[int] = []
        L_D = 0
        for idx in ranked_indices:
            d_len = demo_lengths[idx]
            if L_D + d_len > demo_cap:
                # If no demo fit yet and demo_cap > 0, keep the highest-PPL demo
                # so coarse selection doesn't drop all examples unexpectedly.
                if not selected_set and demo_cap > 0:
                    selected_set.append(idx)
                    L_D += d_len
                break
            selected_set.append(idx)
            L_D += d_len

        # Preserve original order of selected demonstrations in the prompt.
        selected_indices = sorted(selected_set)

        # Step 12 — Eq. (3): Allocate remaining budget to instruction and question.
        if (L_ins + L_que) > 0:
            delta_tau = (demo_cap - L_D) / (L_ins + L_que)
        else:
            delta_tau = 0.0

        # Eq. (6): Per-component rates, clamped to [0, 1].
        # Note: When demo_cap < L_dems, if L_D <= tau_dems * L_dems we can give
        # delta_tau directly; when k > 1 and L_D ~ k * tau_dems * L_dems, we
        # reconcile eff_tau_dems so final token count accurately hits tau * L_total.
        eff_tau_ins = _clamp01(tau_ins + max(0.0, delta_tau)) if L_ins > 0 else 0.0
        eff_tau_que = _clamp01(tau_que + max(0.0, delta_tau)) if L_que > 0 else 0.0

        # Ensure ins + que don't consume more than target_total_tokens.
        est_ins_que = eff_tau_ins * L_ins + eff_tau_que * L_que
        if est_ins_que > target_total_tokens and est_ins_que > 0:
            scale = target_total_tokens / est_ins_que
            eff_tau_ins *= scale
            eff_tau_que *= scale
            est_ins_que = target_total_tokens

        if L_D > 0:
            remaining_for_demos = max(0.0, target_total_tokens - est_ins_que)
            eff_tau_dems = _clamp01(remaining_for_demos / L_D)
        else:
            eff_tau_dems = 0.0

        # Build ordered component list for ITPC (Algorithm 2).
        segments = []
        if ins_text:
            segments.append(
                ComponentSegment(kind="instruction", text=ins_text, target_rate=eff_tau_ins)
            )
        for idx in selected_indices:
            segments.append(
                ComponentSegment(
                    kind="demonstration",
                    text=demos[idx],
                    target_rate=eff_tau_dems,
                    source_index=idx,
                )
            )
        if que_text:
            segments.append(
                ComponentSegment(kind="question", text=que_text, target_rate=eff_tau_que)
            )

        return BudgetAllocation(
            components=segments,
            tau=tau,
            tau_ins=tau_ins,
            tau_dems=tau_dems,
            tau_que=tau_que,
            delta_tau=delta_tau,
            eff_tau_ins=eff_tau_ins,
            eff_tau_dems=eff_tau_dems,
            eff_tau_que=eff_tau_que,
            L_total=L_total,
            L_ins=L_ins,
            L_dems=L_dems,
            L_que=L_que,
            L_D=L_D,
            granular_control_k=self.k,
            structured=True,
            demo_perplexities=demo_ppls,
            selected_demo_indices=selected_indices,
        )
