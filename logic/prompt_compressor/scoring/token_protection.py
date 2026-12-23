"""Heuristic detection of protected tokens and filler words aligned to BPE tokens."""

from __future__ import annotations

import re
from typing import Iterable, List, Sequence, Set, Tuple

# Essential words that change logical meaning or structure if dropped.
NEGATION_PATTERNS = (
    re.compile(r"\b(?:not|never|no)\b", re.IGNORECASE),
    re.compile(r"\b\w*n't\b", re.IGNORECASE),
)

DISCOURSE_CONNECTOR_PATTERN = re.compile(
    r"\b(?:because|therefore|however|but|although|since|unless)\b",
    re.IGNORECASE,
)

# Dates, numbers, percentages, currencies, and numeric values with common units.
_UNITS = (
    r"%|ms|s|sec|secs|second|seconds|min|mins|minute|minutes|hr|hrs|hour|hours|"
    r"day|days|wk|wks|week|weeks|mo|mos|month|months|yr|yrs|year|years|"
    r"KB|MB|GB|TB|PB|B|KiB|MiB|GiB|TiB|Hz|kHz|MHz|GHz|"
    r"px|em|rem|kg|g|mg|km|m|cm|mm|mi|ft|in|lb|oz|°C|°F|"
    r"tokens?|req/s|rps|fps|bps|kbps|Mbps|Gbps|qps"
)

_MONTHS = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)

NUMERIC_AND_DATE_PATTERNS = (
    # ISO dates (2026-12-22) and numeric dates (12/22/2026, 22-12-2026)
    re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b"),
    re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"),
    # Month-name dates (Dec 22, 2026 or 22 December 2026)
    re.compile(rf"\b(?:{_MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b", re.IGNORECASE),
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTHS})(?:,?\s+\d{{4}})?\b", re.IGNORECASE),
    # Numbers with optional currency prefix and optional unit suffix
    re.compile(
        rf"(?:[$€£₹]\s?)?\b\d+(?:[.,]\d+)*(?:\s?(?:{_UNITS})(?!\w))?",
        re.IGNORECASE,
    ),
    # Standalone percentages like 50% (handled above, kept explicit for safety)
    re.compile(r"\d+(?:\.\d+)?%"),
)

# Code spans and identifier patterns.
CODE_PATTERNS = (
    re.compile(r"`[^`\n]+`"),
    re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*_[a-zA-Z0-9_]+\b"),  # snake_case / __dunder__
    re.compile(r"\b[a-z][a-zA-Z0-9]*[A-Z][a-zA-Z0-9]*\b"),  # camelCase
    re.compile(r"\b[A-Z][a-z0-9]+[A-Z][a-zA-Z0-9]*\b"),  # PascalCase (e.g. FastAPI)
    re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]+)+\b"),  # dotted.name
    re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*(?=\()"),  # function_call( (no space before paren)
)

# Multi-letter uppercase acronyms (TLS, API, SQL, CPU) and slash acronyms (I/O, CI/CD, R/W).
ACRONYM_PATTERN = re.compile(r"\b(?:[A-Z]{2,}|[A-Z]+/[A-Z]+)\b")

# Filler / hedge words that should be dropped first when budget is tight.
FILLER_WORDS: Set[str] = {
    "very",
    "basically",
    "just",
    "actually",
    "really",
    "quite",
}

_FILLER_PATTERN = re.compile(
    r"\b(?:" + "|".join(sorted(FILLER_WORDS)) + r")\b",
    re.IGNORECASE,
)

# Matches capitalized words for proper-noun heuristic.
_CAPITALIZED_WORD_PATTERN = re.compile(r"\b[A-Z][a-z]{1,}\b")

# Sentence boundary detector used to avoid treating every sentence-initial word as a proper noun.
_SENTENCE_START_RE = re.compile(r"(?:^|[.!?]\s+|\n+\s*)([\"'(\[]*)$")

# Common words that are sometimes capitalized in prose/headings without being proper nouns.
_NON_ENTITY_CAPITALIZED = {
    "A", "An", "The", "This", "That", "These", "Those",
    "He", "She", "It", "We", "They", "You", "His", "Her", "Its", "Our", "Their",
    "In", "On", "At", "To", "For", "From", "With", "By", "Of", "As", "If", "When",
    "While", "Where", "What", "Which", "Who", "Why", "How", "Please", "Note",
    "Yes", "No", "Not", "And", "Or", "So", "Then", "Also", "First", "Second",
    "Third", "Finally", "Always", "Never", "Make", "Ensure", "Keep", "Use",
    "Do", "Does", "Did", "Is", "Are", "Was", "Were", "Be", "Can", "Could",
    "Will", "Would", "Should", "Must", "May", "Might",
}


def _build_token_spans(decoded_pieces: Sequence[str]) -> Tuple[str, List[Tuple[int, int]]]:
    """
    Concatenate decoded token fragments and track each token's non-whitespace
    character span (start, end) in the reconstructed text.
    """
    parts: List[str] = []
    spans: List[Tuple[int, int]] = []
    cursor = 0

    for piece in decoded_pieces:
        piece_len = len(piece)
        leading_ws = piece_len - len(piece.lstrip())
        trailing_ws = piece_len - len(piece.rstrip())
        start = cursor + leading_ws
        end = cursor + piece_len - trailing_ws
        if end < start:
            # Pure whitespace token: keep zero-width span at cursor so it won't match.
            start = cursor
            end = cursor
        parts.append(piece)
        spans.append((start, end))
        cursor += piece_len

    return "".join(parts), spans


def _collect_regex_spans(text: str, patterns: Iterable[re.Pattern[str]]) -> List[Tuple[int, int]]:
    """Collect all (start, end) character spans matched by the given regex patterns."""
    matched: List[Tuple[int, int]] = []
    for pattern in patterns:
        for match in pattern.finditer(text):
            if match.end() > match.start():
                matched.append((match.start(), match.end()))
    return matched


def _collect_proper_noun_spans(text: str) -> List[Tuple[int, int]]:
    """
    Detect capitalized proper nouns and acronyms using lightweight heuristics.

    - Multi-letter ALL-CAPS acronyms (API, TLS, SQL, GPU) are protected anywhere.
    - Mid-sentence capitalized words are protected unless in common stopwords.
    - Sentence-initial capitalized words are protected if they also appear
      capitalized mid-sentence elsewhere in the text.
    """
    matched: List[Tuple[int, int]] = []

    for match in ACRONYM_PATTERN.finditer(text):
        matched.append((match.start(), match.end()))

    candidates: List[Tuple[int, int, str, bool]] = []
    mid_sentence_entities: Set[str] = set()

    for match in _CAPITALIZED_WORD_PATTERN.finditer(text):
        word = match.group(0)
        if word in _NON_ENTITY_CAPITALIZED:
            continue
        prefix = text[: match.start()]
        is_sentence_start = bool(_SENTENCE_START_RE.search(prefix))
        candidates.append((match.start(), match.end(), word, is_sentence_start))
        if not is_sentence_start:
            mid_sentence_entities.add(word)

    for start, end, word, is_sentence_start in candidates:
        if not is_sentence_start or word in mid_sentence_entities:
            matched.append((start, end))

    return matched


def _mark_overlapping_tokens(
    token_spans: Sequence[Tuple[int, int]],
    target_spans: Sequence[Tuple[int, int]],
) -> List[bool]:
    """Return a boolean mask marking tokens whose non-whitespace span overlaps any target span."""
    mask = [False] * len(token_spans)
    if not target_spans or not token_spans:
        return mask

    # Sort target spans for a simple, fast overlap check.
    sorted_targets = sorted(target_spans)
    t_idx = 0
    num_targets = len(sorted_targets)

    for i, (tok_start, tok_end) in enumerate(token_spans):
        if tok_end <= tok_start:
            # Skip pure whitespace tokens.
            continue
        while t_idx < num_targets and sorted_targets[t_idx][1] <= tok_start:
            t_idx += 1
        scan = t_idx
        while scan < num_targets and sorted_targets[scan][0] < tok_end:
            if sorted_targets[scan][1] > tok_start:
                mask[i] = True
                break
            scan += 1

    return mask


def detect_protected_tokens(decoded_pieces: Sequence[str]) -> List[bool]:
    """
    Detect tokens that must be preserved regardless of surprisal score.

    Protects:
    - Negations ("not", "n't", "never", "no", and negated contractions)
    - Numbers, units, percentages, and dates
    - Capitalized proper nouns / acronyms (lightweight heuristic)
    - Code identifiers (backtick spans, camelCase, PascalCase, snake_case,
      dotted names, and function calls)
    - Essential discourse connectors ("because", "therefore", "however",
      "but", "although", "since", "unless")

    Args:
        decoded_pieces: Decoded single-token text fragments aligned 1:1 with token IDs.

    Returns:
        Boolean mask aligned with `decoded_pieces` (True = protected).
    """
    if not decoded_pieces:
        return []

    full_text, token_spans = _build_token_spans(decoded_pieces)
    protected_spans: List[Tuple[int, int]] = []
    protected_spans.extend(_collect_regex_spans(full_text, NEGATION_PATTERNS))
    protected_spans.extend(_collect_regex_spans(full_text, (DISCOURSE_CONNECTOR_PATTERN,)))
    protected_spans.extend(_collect_regex_spans(full_text, NUMERIC_AND_DATE_PATTERNS))
    protected_spans.extend(_collect_regex_spans(full_text, CODE_PATTERNS))
    protected_spans.extend(_collect_proper_noun_spans(full_text))

    return _mark_overlapping_tokens(token_spans, protected_spans)


def detect_filler_tokens(decoded_pieces: Sequence[str]) -> List[bool]:
    """
    Detect filler/hedge words that should be dropped first when compressing.

    Matches: "very", "basically", "just", "actually", "really", "quite".

    Args:
        decoded_pieces: Decoded single-token text fragments aligned 1:1 with token IDs.

    Returns:
        Boolean mask aligned with `decoded_pieces` (True = filler word).
    """
    if not decoded_pieces:
        return []

    full_text, token_spans = _build_token_spans(decoded_pieces)
    filler_spans = _collect_regex_spans(full_text, (_FILLER_PATTERN,))
    return _mark_overlapping_tokens(token_spans, filler_spans)
