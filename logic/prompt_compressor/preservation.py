"""Exact preservation of code blocks, inline code, URLs, and user-protected phrases.

Uses deterministic placeholder tokens during LLMLingua-2 compression so protected
content is never altered by the token classifier. Placeholders are also passed
to LLMLingua-2 via `force_tokens`, and if a very aggressive compression rate
still drops or splits a placeholder, the original content is safely restored
in its original relative order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

# Combined code regex so closing backticks of a fenced block never pair with
# the opening backtick of a later inline code span.
_CODE_SPAN_RE = re.compile(r"(?P<fenced>```[\s\S]*?```)|(?P<inline>`[^`\n]+`)")
# HTTP/HTTPS URLs (excluding trailing sentence punctuation).
_URL_RE = re.compile(r"https?://[^\s<>()\[\]{}\"']+(?<![.,;:!?])")

_PLACEHOLDER_PREFIX = "KEEPBLK"
_PLACEHOLDER_SUFFIX = "END"


@dataclass(frozen=True)
class PreservedItem:
    """Metadata for a single exact span protected during compression."""

    placeholder: str
    original_text: str
    kind: str  # "fenced_code" | "inline_code" | "url" | "phrase"
    order: int
    relative_position: float  # 0.0..1.0 position in the original prompt


@dataclass(frozen=True)
class MaskingResult:
    """Result of replacing protected spans with placeholders."""

    masked_text: str
    items: List[PreservedItem] = field(default_factory=list)

    @property
    def placeholders(self) -> List[str]:
        return [item.placeholder for item in self.items]


def _make_placeholder(index: int, existing_text: str) -> str:
    """Generate a distinctive placeholder token guaranteed not to collide with input text."""
    candidate = f"{_PLACEHOLDER_PREFIX}{index}{_PLACEHOLDER_SUFFIX}"
    salt = 0
    while candidate in existing_text:
        salt += 1
        candidate = f"{_PLACEHOLDER_PREFIX}{salt}X{index}{_PLACEHOLDER_SUFFIX}"
    return candidate


def _collect_non_overlapping_spans(
    text: str,
    preserve_code: bool,
    preserve_urls: bool,
    protected_phrases: Optional[Sequence[str]],
) -> List[Tuple[int, int, str]]:
    """
    Collect non-overlapping (start, end, kind) spans in priority order:
    1. Fenced code blocks
    2. Inline code spans
    3. URLs
    4. User-specified exact phrases (longest first)
    """
    occupied: List[Tuple[int, int]] = []
    collected: List[Tuple[int, int, str]] = []

    def _overlaps(start: int, end: int) -> bool:
        for occ_s, occ_e in occupied:
            if start < occ_e and end > occ_s:
                return True
        return False

    def _add_matches(pattern: re.Pattern[str], kind: str) -> None:
        for match in pattern.finditer(text):
            start, end = match.start(), match.end()
            if end <= start or _overlaps(start, end):
                continue
            occupied.append((start, end))
            collected.append((start, end, kind))

    if preserve_code:
        for match in _CODE_SPAN_RE.finditer(text):
            start, end = match.start(), match.end()
            if end <= start or _overlaps(start, end):
                continue
            kind = "fenced_code" if match.group("fenced") is not None else "inline_code"
            occupied.append((start, end))
            collected.append((start, end, kind))

    if preserve_urls:
        _add_matches(_URL_RE, "url")

    if protected_phrases:
        # Deduplicate, strip empties, and match longest phrase first so
        # overlapping terms keep the full phrase intact.
        cleaned_phrases = sorted(
            {p for p in protected_phrases if isinstance(p, str) and p.strip()},
            key=len,
            reverse=True,
        )
        for phrase in cleaned_phrases:
            _add_matches(re.compile(re.escape(phrase)), "phrase")

    collected.sort(key=lambda item: item[0])
    return collected


def mask_preserved_content(
    text: str,
    preserve_code: bool = True,
    preserve_urls: bool = True,
    protected_phrases: Optional[Sequence[str]] = None,
) -> MaskingResult:
    """
    Replace protected spans in `text` with unique placeholders.

    Args:
        text: Original prompt text (never modified in place).
        preserve_code: Protect fenced code blocks and inline code exactly.
        preserve_urls: Protect HTTP/HTTPS URLs exactly.
        protected_phrases: Optional list of user-specified exact phrases,
            identifiers, or technical terms.

    Returns:
        MaskingResult containing masked text and ordered PreservedItem records.
    """
    if not text:
        return MaskingResult(masked_text=text, items=[])

    spans = _collect_non_overlapping_spans(
        text=text,
        preserve_code=preserve_code,
        preserve_urls=preserve_urls,
        protected_phrases=protected_phrases,
    )
    if not spans:
        return MaskingResult(masked_text=text, items=[])

    text_len = max(len(text), 1)
    parts: List[str] = []
    items: List[PreservedItem] = []
    cursor = 0

    for order, (start, end, kind) in enumerate(spans):
        original_fragment = text[start:end]
        placeholder = _make_placeholder(order, text)
        parts.append(text[cursor:start])
        # Pad with a space only if glued directly to a letter/digit so the
        # BERT WordPiece tokenizer sees the placeholder as a clean token boundary.
        need_leading_space = start > 0 and text[start - 1].isalnum()
        need_trailing_space = end < len(text) and text[end].isalnum()
        if need_leading_space:
            parts.append(" ")
        parts.append(placeholder)
        if need_trailing_space:
            parts.append(" ")
        items.append(
            PreservedItem(
                placeholder=placeholder,
                original_text=original_fragment,
                kind=kind,
                order=order,
                relative_position=start / text_len,
            )
        )
        cursor = end

    parts.append(text[cursor:])
    return MaskingResult(masked_text="".join(parts), items=items)


def _find_placeholder_regex(placeholder: str) -> re.Pattern[str]:
    """
    Match a placeholder even if the model's tokenizer inserted whitespace
    between its characters during decoding.
    """
    pattern = r"\s*".join(re.escape(ch) for ch in placeholder)
    return re.compile(pattern)


def restore_preserved_content(
    compressed_text: str,
    masking_result: MaskingResult,
) -> str:
    """
    Restore all preserved spans back into `compressed_text` in original order.

    If a placeholder was dropped by LLMLingua-2 at an aggressive compression rate,
    its original content is re-inserted at the right ordered position relative to
    the surviving placeholders (or relative text offset if none survived).
    """
    items = masking_result.items
    if not items:
        return compressed_text

    result = compressed_text
    found_positions: dict[int, int] = {}

    # First pass: replace any placeholders present in the compressed text.
    for item in items:
        exact_idx = result.find(item.placeholder)
        if exact_idx != -1:
            found_positions[item.order] = exact_idx
            result = (
                result[:exact_idx]
                + item.original_text
                + result[exact_idx + len(item.placeholder) :]
            )
            continue

        # Fallback: tolerate tokenizer-inserted whitespace inside placeholder.
        flex_match = _find_placeholder_regex(item.placeholder).search(result)
        if flex_match:
            found_positions[item.order] = flex_match.start()
            result = (
                result[: flex_match.start()]
                + item.original_text
                + result[flex_match.end() :]
            )

    # Check whether any preserved item was dropped by the token classifier.
    missing = [item for item in items if item.order not in found_positions]
    if not missing:
        return result

    # Recompute current character spans of surviving items so missing items are
    # re-inserted strictly in their original relative order.
    present_spans: dict[int, Tuple[int, int]] = {}
    search_from = 0
    for item in items:
        if item.order in found_positions:
            idx = result.find(item.original_text, search_from)
            if idx == -1:
                idx = result.find(item.original_text)
            if idx != -1:
                present_spans[item.order] = (idx, idx + len(item.original_text))
                search_from = idx + len(item.original_text)

    for item in missing:
        # Place after the nearest preceding present item if one exists.
        prev_orders = [o for o in present_spans if o < item.order]
        next_orders = [o for o in present_spans if o > item.order]

        if prev_orders:
            anchor_end = present_spans[max(prev_orders)][1]
            sep = "\n" if item.kind == "fenced_code" else " "
            insertion = f"{sep}{item.original_text}"
            insert_at = anchor_end
        elif next_orders:
            anchor_start = present_spans[min(next_orders)][0]
            sep = "\n" if item.kind == "fenced_code" else " "
            insertion = f"{item.original_text}{sep}"
            insert_at = anchor_start
        else:
            # No other preserved item survived: insert near proportional offset.
            approx_idx = int(round(item.relative_position * len(result)))
            # Snap to nearest whitespace boundary so we don't split a word.
            while 0 < approx_idx < len(result) and not result[approx_idx].isspace():
                approx_idx += 1
            if item.kind == "fenced_code":
                insertion = (f"\n{item.original_text}\n" if result else item.original_text)
            else:
                prefix = " " if approx_idx > 0 and not result[approx_idx - 1].isspace() else ""
                suffix = " " if approx_idx < len(result) and not result[approx_idx].isspace() else ""
                insertion = f"{prefix}{item.original_text}{suffix}"
            insert_at = approx_idx

        result = result[:insert_at] + insertion + result[insert_at:]
        shift = len(insertion)
        updated_spans: dict[int, Tuple[int, int]] = {}
        for o, (s, e) in present_spans.items():
            if s >= insert_at:
                updated_spans[o] = (s + shift, e + shift)
            else:
                updated_spans[o] = (s, e)
        updated_spans[item.order] = (insert_at, insert_at + len(insertion))
        present_spans = updated_spans

    return result
