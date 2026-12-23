"""Atomic whole-word grouping over BPE tokens.

Prevents subword-level truncation (e.g. 'microservice' -> 'micro',
'observability' -> 'observ', 'rearranged' -> 'reanged') by grouping all
subword tokens belonging to the same word into a single atomic unit that is
either kept completely or dropped completely.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from prompt_compressor.scoring.token_scorer import TokenScore

# Punctuation that can safely separate from adjacent words without corrupting them.
_STANDALONE_PUNCT = set(",;:!?()[]{}\"\u201c\u201d")
# Connectors that bind two adjacent word parts together (e.g. high-throughput, I/O, 3.14, user_id).
_INTERNAL_CONNECTORS = set("-/._@'’+=")
# Prefix symbols that stay bound to a following number/word (e.g. $10, #1, ~50).
_PREFIX_SYMBOLS = set("$€£₹#~")
# Suffix symbols that stay bound to a preceding number/word (e.g. 50%, 10x).
_SUFFIX_SYMBOLS = set("%°")


@dataclass(frozen=True)
class WordUnit:
    """An atomic word/symbol unit composed of one or more contiguous TokenScores."""

    unit_index: int
    tokens: Tuple[TokenScore, ...]
    token_count: int
    text: str
    mean_surprisal: float
    perplexity: float
    importance_score: float
    is_protected: bool
    is_filler: bool
    is_whitespace: bool
    is_punctuation: bool
    is_sentence_end: bool
    is_special: bool
    is_anchor: bool


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _compute_backtick_flags(pieces: Sequence[str]) -> List[bool]:
    """Return a boolean list indicating tokens inside (or delimiting) inline `code` spans."""
    n = len(pieces)
    in_code = [False] * n
    full_parts: List[str] = []
    spans: List[Tuple[int, int]] = []
    cursor = 0
    for piece in pieces:
        full_parts.append(piece)
        spans.append((cursor, cursor + len(piece)))
        cursor += len(piece)

    full_text = "".join(full_parts)
    pos = 0
    while True:
        start = full_text.find("`", pos)
        if start == -1:
            break
        end = full_text.find("`", start + 1)
        if end == -1 or "\n" in full_text[start:end]:
            break
        for i, (s, e) in enumerate(spans):
            if e > start and s <= end:
                in_code[i] = True
        pos = end + 1
    return in_code


def _should_merge_with_prev(
    prev_text: str,
    curr_text: str,
    next_text: str,
    prev_in_code: bool,
    curr_in_code: bool,
    prev_is_special: bool,
    curr_is_special: bool,
) -> bool:
    """Decide whether `curr_text` belongs to the same whole-word unit as `prev_text`."""
    if prev_is_special or curr_is_special:
        return False

    # Pure whitespace is always its own separator token.
    if not curr_text or not curr_text.strip() or not prev_text or not prev_text.strip():
        return False

    # If GPT-2 emitted a leading space/newline/tab, this starts a new word unit.
    if curr_text[0].isspace():
        return False

    prev_stripped = prev_text.rstrip()
    curr_stripped = curr_text.strip()
    if not prev_stripped or not curr_stripped:
        return False

    # Keep inline backtick code spans together as one atomic unit.
    if prev_in_code and curr_in_code:
        return True

    prev_last = prev_stripped[-1]
    curr_first = curr_stripped[0]
    curr_last = curr_stripped[-1]

    # Never merge closing/opening standalone delimiters like ',', ';', ':', '(', ')'.
    if all(ch in _STANDALONE_PUNCT for ch in curr_stripped):
        return False
    if all(ch in _STANDALONE_PUNCT for ch in prev_stripped):
        return False

    # Trailing sentence-ending period (not followed immediately by word chars) stays separate
    # so punctuation doesn't lock together with words improperly.
    next_attaches = bool(
        next_text
        and not next_text[0].isspace()
        and next_text.strip()
        and (_is_word_char(next_text.strip()[0]) or next_text.strip()[0] in _INTERNAL_CONNECTORS)
    )
    if curr_stripped in {".", "!", "?", "..."}:
        if curr_stripped == "." and _is_word_char(prev_last) and next_attaches:
            # Decimal or dotted name like 3.14, v2.0, os.path.
            return True
        return False

    # Keep suffixes like '%' or '°' attached to preceding numbers/words (e.g., 50%, 50%.).
    if curr_first in _SUFFIX_SYMBOLS and _is_word_char(prev_last):
        return True

    # Keep currency/prefix symbols attached to following numbers/words (e.g., $10).
    if all(ch in _PREFIX_SYMBOLS for ch in prev_stripped) and _is_word_char(curr_first):
        return True

    # Internal connectors (hyphen, slash, dot, underscore, apostrophe, @, +, =)
    # bind sub-parts like high-throughput, I/O, 2026-12-22, don't, a@b.com.
    if prev_last in _INTERNAL_CONNECTORS and (_is_word_char(curr_first) or curr_first in _INTERNAL_CONNECTORS):
        return True
    if curr_first in _INTERNAL_CONNECTORS and _is_word_char(prev_last):
        # For trailing apostrophe or hyphen without continuation, still keep contractions like don't / 's.
        if curr_first in {"'", "’"}:
            return True
        if len(curr_stripped) > 1 or next_attaches:
            return True
        if curr_stripped == "_" and _is_word_char(prev_last):
            return True
        return False

    # Standard BPE subword continuation: alphanumeric/word chars without leading space
    # ALWAYS belong to the same word as the preceding token.
    if _is_word_char(prev_last) or _is_word_char(curr_first):
        # Avoid merging across trailing sentence punctuation (e.g., 'end.Start' only if punct).
        if prev_last in _STANDALONE_PUNCT or prev_last in {"!", "?"}:
            return False
        if prev_last == "." and not (_is_word_char(curr_first) or curr_first in _INTERNAL_CONNECTORS):
            return False
        return True

    # Trailing parenthesis pair '()' on a function call stays separate only if prev wasn't a word.
    return False


def _build_word_unit(unit_index: int, tokens: List[TokenScore]) -> WordUnit:
    """Aggregate token-level scores into one atomic WordUnit."""
    tok_tuple = tuple(tokens)
    text = "".join(t.decoded_text for t in tok_tuple)
    is_special = all(t.is_special for t in tok_tuple)
    is_whitespace = all(t.is_whitespace for t in tok_tuple)
    is_punctuation = not is_whitespace and all(t.is_punctuation for t in tok_tuple)
    is_sentence_end = any(t.is_sentence_end for t in tok_tuple) and not any(
        any(ch.isalnum() for ch in t.decoded_text) for t in tok_tuple
    )
    is_protected = any(t.is_protected for t in tok_tuple) and not is_special
    is_filler = (
        not is_protected
        and not is_whitespace
        and not is_special
        and all(t.is_filler or t.is_whitespace for t in tok_tuple)
    )
    is_anchor = tok_tuple[0].index == 0

    non_special = [t for t in tok_tuple if not t.is_special]
    prior_tokens = [t for t in non_special if t.has_prior_context]
    if prior_tokens:
        mean_surprisal = sum(t.surprisal for t in prior_tokens) / len(prior_tokens)
    elif non_special:
        mean_surprisal = sum(t.importance_score for t in non_special) / len(non_special)
    else:
        mean_surprisal = 0.0

    perplexity = 1.0 if is_special else math.exp(min(max(mean_surprisal, 0.0), 50.0))

    if non_special:
        importance_score = sum(t.importance_score for t in non_special) / len(non_special)
    else:
        importance_score = 0.0

    return WordUnit(
        unit_index=unit_index,
        tokens=tok_tuple,
        token_count=len(tok_tuple),
        text=text,
        mean_surprisal=mean_surprisal,
        perplexity=perplexity,
        importance_score=importance_score,
        is_protected=is_protected,
        is_filler=is_filler,
        is_whitespace=is_whitespace,
        is_punctuation=is_punctuation,
        is_sentence_end=is_sentence_end,
        is_special=is_special,
        is_anchor=is_anchor,
    )


def group_tokens_into_units(scored_tokens: Sequence[TokenScore]) -> List[WordUnit]:
    """
    Partition a sequence of TokenScores into atomic whole-word WordUnits.

    Guarantees that subword tokens belonging to the same word (like
    [' micro', 'service'] or [' re', 'arr', 'anged']) are always grouped
    together so selection never strips characters from inside a word.
    """
    n = len(scored_tokens)
    if n == 0:
        return []

    pieces = [t.decoded_text for t in scored_tokens]
    in_code = _compute_backtick_flags(pieces)

    groups: List[List[TokenScore]] = [[scored_tokens[0]]]
    for i in range(1, n):
        prev_tok = scored_tokens[i - 1]
        curr_tok = scored_tokens[i]
        next_text = pieces[i + 1] if i + 1 < n else ""

        if _should_merge_with_prev(
            prev_text=pieces[i - 1],
            curr_text=pieces[i],
            next_text=next_text,
            prev_in_code=in_code[i - 1],
            curr_in_code=in_code[i],
            prev_is_special=prev_tok.is_special,
            curr_is_special=curr_tok.is_special,
        ):
            groups[-1].append(curr_tok)
        else:
            groups.append([curr_tok])

    return [_build_word_unit(idx, grp) for idx, grp in enumerate(groups)]


def find_word_boundary_positions(decoded_pieces: Sequence[str]) -> List[int]:
    """
    Return token indices where a safe word boundary occurs (used to split long
    prompts into ITPC segments without cutting any word in half).
    """
    n = len(decoded_pieces)
    if n == 0:
        return []

    in_code = _compute_backtick_flags(decoded_pieces)
    boundaries = [0]
    for i in range(1, n):
        next_text = decoded_pieces[i + 1] if i + 1 < n else ""
        if not _should_merge_with_prev(
            prev_text=decoded_pieces[i - 1],
            curr_text=decoded_pieces[i],
            next_text=next_text,
            prev_in_code=in_code[i - 1],
            curr_in_code=in_code[i],
            prev_is_special=False,
            curr_is_special=False,
        ):
            boundaries.append(i)
    return boundaries
