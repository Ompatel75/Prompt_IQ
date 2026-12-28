"""Splits raw extracted text into TEXT and CODE segments.

Strategy:
(a) Match fenced code blocks (``` or ~~~) first — trust them unconditionally
    regardless of programming language.
(b) Split remaining non-fenced text into paragraphs and score each paragraph
    with 4 independent heuristic signals:
      1. Symbol / bracket density (or multiple multi-char code operators)
      2. Multi-language keyword / declaration patterns (Python, JS/TS, C/C++/Java/C#,
         Go, Rust, SQL, Bash, comments)
      3. Indentation ratio across multi-line paragraphs
      4. Code-like line endings (; { } : ,)
    Require at least 2 independent signals before classifying a paragraph as CODE
    so ordinary prose with occasional colons or parentheses is never misclassified.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from pdf_handler.segment import Segment, SegmentType

_FENCE_OPEN_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})[ \t]*([\w+#.-]*)[ \t]*$")
_PARAGRAPH_SPLIT_RE = re.compile(r"(?:\r?\n)[ \t]*(?:\r?\n)+")

# Single-character code symbols used for symbol-density calculation.
_CODE_SYMBOL_CHARS = set("{}[]()<>;=+-*/&|^~%!@#\\")
# Strong multi-character operators commonly found in code.
_MULTI_CHAR_OP_RE = re.compile(r"=>|->|::|==|!=|<=|>=|&&|\|\||:=|\+=|-=|\*=|/=|<<|>>|\.\.\.")

# Language-specific declaration/keyword patterns for multi-language detection.
_LANGUAGE_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "python": (
        re.compile(r"(?m)^\s*(?:async\s+)?def\s+[A-Za-z_]\w*\s*\("),
        re.compile(r"(?m)^\s*class\s+[A-Za-z_]\w*(?:\s*\(|\s*:)"),
        re.compile(r"(?m)^\s*(?:from\s+[\w.]+\s+import|import\s+[\w.]+)"),
        re.compile(r"(?m)^\s*(?:elif\s+|except(?:\s+\w+)?\s*:|finally\s*:|with\s+.+:)"),
        re.compile(r"(?m)^\s*(?:return|yield|raise|await)\b"),
        re.compile(r"(?m)^\s*for\s+\w+(?:\s*,\s*\w+)*\s+in\s+.+:"),
        re.compile(r"(?m)^\s*if\s+.+:\s*$"),
        re.compile(r"\blambda\s+[\w,\s]+:"),
    ),
    "javascript": (
        re.compile(r"(?m)^\s*(?:export\s+)?(?:async\s+)?function\s+[A-Za-z_$]\w*\s*\("),
        re.compile(r"(?m)^\s*(?:const|let|var)\s+[A-Za-z_$][\w$]*\s*="),
        re.compile(r"\bconsole\.(?:log|error|warn|info)\s*\("),
        re.compile(r"\bmodule\.exports\b"),
        re.compile(r"=>"),
        re.compile(r"(?m)^\s*return\s+.+;"),
        re.compile(r"\b(?:document|window)\.\w+"),
    ),
    "sql": (
        re.compile(r"(?m)^\s*SELECT\s+.+"),
        re.compile(r"(?m)^\s*FROM\s+[A-Za-z_][\w.]*"),
        re.compile(r"(?m)^\s*WHERE\s+.+"),
        re.compile(r"(?m)^\s*(?:INNER|LEFT|RIGHT|FULL|CROSS)?\s*JOIN\s+[A-Za-z_][\w.]*"),
        re.compile(r"(?m)^\s*(?:GROUP|ORDER)\s+BY\s+.+"),
        re.compile(r"(?m)^\s*INSERT\s+INTO\s+[A-Za-z_][\w.]*"),
        re.compile(r"(?m)^\s*UPDATE\s+[A-Za-z_][\w.]*\s+SET\b"),
        re.compile(r"(?m)^\s*DELETE\s+FROM\s+[A-Za-z_][\w.]*"),
        re.compile(r"(?m)^\s*CREATE\s+(?:TABLE|INDEX|VIEW)\s+"),
        re.compile(r"(?m)^\s*HAVING\s+.+"),
    ),
    "c_like": (
        re.compile(r"(?m)^\s*#include\s*[<\"][^>\"]+[>\"]"),
        re.compile(r"(?m)^\s*(?:public|private|protected)\s+(?:static\s+)?[\w<>\[\]]+\s+\w+"),
        re.compile(r"(?m)^\s*(?:int|void|char|float|double|bool|long|String)\s+[A-Za-z_]\w*\s*[(=;]"),
        re.compile(r"\b(?:std::|System\.out\.|printf\s*\(|Console\.Write)"),
    ),
    "go": (
        re.compile(r"(?m)^\s*func\s+(?:\([^)]+\)\s*)?[A-Za-z_]\w*\s*\("),
        re.compile(r"(?m)^\s*package\s+[a-z_]\w*\s*$"),
        re.compile(r":="),
        re.compile(r"\bfmt\.Print(?:f|ln)?\s*\("),
    ),
    "rust": (
        re.compile(r"(?m)^\s*(?:pub\s+)?fn\s+[A-Za-z_]\w*\s*\("),
        re.compile(r"(?m)^\s*(?:pub\s+)?struct\s+[A-Za-z_]\w*"),
        re.compile(r"(?m)^\s*impl(?:\s*<[^>]+>)?\s+[A-Za-z_]\w*"),
        re.compile(r"\bprintln!\s*\("),
        re.compile(r"(?m)^\s*let\s+(?:mut\s+)?[a-z_]\w*\s*="),
    ),
    "bash": (
        re.compile(r"(?m)^\s*#!/(?:usr/)?bin/(?:env\s+)?(?:bash|sh|zsh)"),
        re.compile(r"(?m)^\s*(?:export\s+[A-Z_]\w*=|echo\s+|grep\s+|curl\s+|pip\s+install\s+|docker\s+)"),
    ),
}

# Line-start comment markers common across languages.
_COMMENT_LINE_RE = re.compile(r"(?m)^\s*(?://|/\*|\*/|--\s|#(?!\s*[A-Z][a-z]+\s*$))")

# Strong single-line syntax that indicates SQL clause line-ending or statement structure.
_SQL_CLAUSE_START_RE = re.compile(
    r"(?m)^\s*(?:SELECT|FROM|WHERE|JOIN|INNER\s+JOIN|LEFT\s+JOIN|RIGHT\s+JOIN|"
    r"GROUP\s+BY|ORDER\s+BY|HAVING|LIMIT|INSERT\s+INTO|UPDATE|DELETE\s+FROM|"
    r"CREATE\s+TABLE|VALUES|SET)\b"
)


def _extract_fenced_blocks(raw_text: str) -> List[Tuple[str, str, Optional[str], Optional[str]]]:
    """
    Parse `raw_text` into an ordered list of tuples:
        (kind, content, language, fence_marker)
    where `kind` is either "TEXT" or "CODE".

    Handles both backtick (```) and tilde (~~~) fences of length >= 3.
    """
    lines = raw_text.splitlines(keepends=True)
    chunks: List[Tuple[str, str, Optional[str], Optional[str]]] = []
    text_buf: List[str] = []
    code_buf: List[str] = []

    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_marker = ""
    fence_lang: Optional[str] = None

    def _flush_text() -> None:
        if text_buf:
            combined = "".join(text_buf)
            if combined.strip():
                chunks.append(("TEXT", combined, None, None))
            text_buf.clear()

    for line in lines:
        stripped_eol = line.rstrip("\r\n")
        if not in_fence:
            open_match = _FENCE_OPEN_RE.match(stripped_eol)
            if open_match:
                _flush_text()
                fence_marker = open_match.group(1)
                fence_char = fence_marker[0]
                fence_len = len(fence_marker)
                lang_raw = open_match.group(2).strip()
                fence_lang = lang_raw or None
                in_fence = True
                code_buf = []
                continue
            text_buf.append(line)
        else:
            # Closing fence: same fence char, length >= opening fence length, only whitespace after.
            close_candidate = stripped_eol.strip()
            if (
                len(close_candidate) >= fence_len
                and all(ch == fence_char for ch in close_candidate)
            ):
                code_text = "".join(code_buf)
                # Strip only the single newline separating the final code line from the closing fence.
                if code_text.endswith("\r\n"):
                    code_text = code_text[:-2]
                elif code_text.endswith("\n"):
                    code_text = code_text[:-1]
                chunks.append(("CODE", code_text, fence_lang, fence_marker))
                in_fence = False
                fence_char = ""
                fence_len = 0
                fence_marker = ""
                fence_lang = None
                code_buf = []
                continue
            code_buf.append(line)

    # Handle unclosed fence gracefully: still preserve collected code lines as CODE.
    if in_fence:
        code_text = "".join(code_buf)
        if code_text.endswith("\r\n"):
            code_text = code_text[:-2]
        elif code_text.endswith("\n"):
            code_text = code_text[:-1]
        chunks.append(("CODE", code_text, fence_lang, fence_marker))
    else:
        _flush_text()

    return chunks


def _score_paragraph_signals(paragraph: str) -> Tuple[List[str], Optional[str]]:
    """
    Evaluate 4 independent heuristic signals on a non-fenced paragraph.

    Returns:
        (triggered_signal_names, inferred_language)
    """
    lines = [ln for ln in paragraph.splitlines() if ln.strip()]
    if not lines:
        return [], None

    signals: List[str] = []

    # Signal 1: Symbol / bracket density (or multiple multi-character code operators).
    non_ws = [ch for ch in paragraph if not ch.isspace()]
    symbol_count = sum(1 for ch in non_ws if ch in _CODE_SYMBOL_CHARS)
    symbol_density = symbol_count / len(non_ws) if non_ws else 0.0
    multi_op_hits = len(_MULTI_CHAR_OP_RE.findall(paragraph))
    if symbol_density >= 0.12 or multi_op_hits >= 2:
        signals.append("symbol_density")

    # Signal 2: Multi-language code keyword / declaration patterns.
    lang_scores: dict[str, int] = {}
    total_keyword_hits = 0
    for lang, patterns in _LANGUAGE_PATTERNS.items():
        hits = sum(len(p.findall(paragraph)) for p in patterns)
        if hits > 0:
            lang_scores[lang] = hits
            total_keyword_hits += hits

    comment_hits = len(_COMMENT_LINE_RE.findall(paragraph))
    sql_clause_lines = len(_SQL_CLAUSE_START_RE.findall(paragraph))

    if total_keyword_hits >= 2 or (total_keyword_hits >= 1 and comment_hits >= 1):
        signals.append("keywords")
    elif lang_scores:
        # Unambiguous single-line declaration (e.g. `def foo(x):`, `#include <...>`, `function bar() {`).
        strong_decl = (
            re.search(r"(?m)^\s*(?:async\s+)?def\s+[A-Za-z_]\w*\s*\(", paragraph)
            or re.search(r"(?m)^\s*(?:export\s+)?(?:async\s+)?function\s+[A-Za-z_$]\w*\s*\(", paragraph)
            or re.search(r"(?m)^\s*#include\s*[<\"][^>\"]+[>\"]", paragraph)
            or re.search(r"(?m)^\s*(?:const|let|var)\s+[A-Za-z_$][\w$]*\s*=", paragraph)
            or re.search(r"(?m)^\s*(?:pub\s+)?fn\s+[A-Za-z_]\w*\s*\(", paragraph)
            or re.search(r"(?m)^\s*func\s+(?:\([^)]+\)\s*)?[A-Za-z_]\w*\s*\(", paragraph)
            or (sql_clause_lines >= 2)
        )
        if strong_decl:
            signals.append("keywords")

    # Signal 3: Indentation ratio (requires >= 2 non-empty lines).
    if len(lines) >= 2:
        indented_lines = sum(
            1 for ln in lines if ln.startswith(("  ", "\t"))
        )
        if (indented_lines / len(lines)) >= 0.4:
            signals.append("indentation")

    # Signal 4: Code-like line endings (; { } : ,) or multi-clause SQL structure.
    hard_end_lines = sum(
        1 for ln in lines if ln.rstrip().endswith((";", "{", "}"))
    )
    soft_end_lines = sum(
        1 for ln in lines if ln.rstrip().endswith((";", "{", "}", ":", ","))
    )
    if (
        (hard_end_lines >= 1 and (hard_end_lines / len(lines)) >= 0.25)
        or (len(lines) >= 2 and (soft_end_lines / len(lines)) >= 0.4)
        or (sql_clause_lines >= 2 and soft_end_lines >= 1)
    ):
        signals.append("line_endings")

    inferred_lang: Optional[str] = None
    if lang_scores:
        best_lang = max(lang_scores.items(), key=lambda item: item[1])[0]
        inferred_lang = best_lang

    return signals, inferred_lang


def classify_paragraph(paragraph: str, min_signals: int = 2) -> Tuple[SegmentType, Optional[str], List[str]]:
    """
    Classify a non-fenced paragraph as `SegmentType.CODE` or `SegmentType.TEXT`.

    Requires at least `min_signals` (default: 2) independent heuristic signals
    to classify as CODE.
    """
    signals, inferred_lang = _score_paragraph_signals(paragraph)
    if len(signals) >= min_signals:
        return SegmentType.CODE, inferred_lang, signals
    return SegmentType.TEXT, None, signals


def split_text_into_segments(
    raw_text: str,
    source: str = "",
    start_order: int = 0,
    min_code_signals: int = 2,
) -> List[Segment]:
    """
    Split `raw_text` into ordered `TEXT` and `CODE` Segment objects.

    (a) Fenced code blocks (``` or ~~~) are extracted first and unconditionally
        marked as CODE regardless of language.
    (b) All remaining text is split into paragraphs and evaluated with a
        multi-signal heuristic requiring at least `min_code_signals` (default 2)
        independent signals to classify as CODE.
    """
    if not raw_text or not raw_text.strip():
        return []

    segments: List[Segment] = []
    order = start_order

    for kind, content, lang, fence_marker in _extract_fenced_blocks(raw_text):
        if kind == "CODE":
            segments.append(
                Segment(
                    type=SegmentType.CODE,
                    content=content,
                    order=order,
                    source=source,
                    language=lang,
                    metadata={
                        "fenced": True,
                        "fence": fence_marker or "```",
                        "detection": "fence",
                    },
                )
            )
            order += 1
            continue

        # Split non-fenced text into paragraphs separated by blank lines.
        paragraphs = [p for p in _PARAGRAPH_SPLIT_RE.split(content) if p.strip()]
        for para in paragraphs:
            # Strip only leading/trailing blank lines while preserving internal indentation.
            cleaned_para = para.strip("\r\n")
            if not cleaned_para.strip():
                continue
            seg_type, inferred_lang, signals = classify_paragraph(
                cleaned_para, min_signals=min_code_signals
            )
            if seg_type == SegmentType.CODE:
                segments.append(
                    Segment(
                        type=SegmentType.CODE,
                        content=cleaned_para,
                        order=order,
                        source=source,
                        language=inferred_lang,
                        metadata={
                            "fenced": False,
                            "fence": "```",
                            "detection": "heuristic",
                            "signals": signals,
                        },
                    )
                )
            else:
                segments.append(
                    Segment(
                        type=SegmentType.TEXT,
                        content=cleaned_para.strip(),
                        order=order,
                        source=source,
                    )
                )
            order += 1

    return segments
