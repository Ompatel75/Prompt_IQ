"""Markdown extractor preserving fenced code blocks and resolving image links."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Set

from pdf_handler.code_detector import _extract_fenced_blocks, split_text_into_segments
from pdf_handler.extractors.base import BaseExtractor
from pdf_handler.segment import Segment, SegmentType

# Matches Markdown image links: ![alt](path) or ![alt](path "optional title")
_IMAGE_LINK_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<target>[^)\n]+)\)")


def _clean_image_target(raw_target: str) -> str:
    """Strip optional Markdown title and surrounding angle brackets from image target."""
    target = raw_target.strip()
    if target.startswith("<") and ">" in target:
        return target[1 : target.index(">")].strip()
    # Drop optional title after whitespace (e.g., path/to/img.png "caption").
    return target.split()[0].strip()


class MarkdownExtractor(BaseExtractor):
    """
    Extracts prose, fenced code blocks, and image references from Markdown files.

    - Fenced code blocks are trusted directly via `code_detector`'s fence path
      (image syntax inside code blocks is left untouched as CODE).
    - Image links `![alt](path)` become IMAGE segments:
        * If the referenced file exists relative to the `.md` file, loads raw bytes.
        * Otherwise preserves an unresolved placeholder rather than dropping it.
    """

    extensions: Set[str] = {".md", ".markdown"}

    def extract(self, file_path: str | Path) -> List[Segment]:
        path = Path(file_path)
        raw_text = path.read_text(encoding="utf-8")
        if not raw_text.strip():
            return []

        source = path.name
        segments: List[Segment] = []
        order = 0

        # Split fenced blocks first so `![alt](img.png)` inside code stays CODE.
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

            cursor = 0
            for match in _IMAGE_LINK_RE.finditer(content):
                before = content[cursor : match.start()]
                if before.strip():
                    before_segments = split_text_into_segments(
                        raw_text=before,
                        source=source,
                        start_order=order,
                    )
                    segments.extend(before_segments)
                    order += len(before_segments)

                alt = match.group("alt")
                raw_target = match.group("target")
                target = _clean_image_target(raw_target)
                raw_markdown = match.group(0)

                resolved_bytes = None
                resolved_ext = None
                is_resolved = False

                is_remote = target.lower().startswith(("http://", "https://", "data:"))
                if not is_remote and target:
                    candidate = (path.parent / target).resolve()
                    if candidate.is_file():
                        resolved_bytes = candidate.read_bytes()
                        resolved_ext = candidate.suffix.lstrip(".").lower() or "bin"
                        is_resolved = True

                segments.append(
                    Segment(
                        type=SegmentType.IMAGE,
                        content="" if is_resolved else raw_markdown,
                        order=order,
                        source=source,
                        image_bytes=resolved_bytes,
                        image_format=resolved_ext,
                        metadata={
                            "alt": alt,
                            "path": target,
                            "resolved": is_resolved,
                            **({} if is_resolved else {"placeholder": raw_markdown}),
                        },
                    )
                )
                order += 1
                cursor = match.end()

            trailing = content[cursor:]
            if trailing.strip():
                trailing_segments = split_text_into_segments(
                    raw_text=trailing,
                    source=source,
                    start_order=order,
                )
                segments.extend(trailing_segments)
                order += len(trailing_segments)

        return segments
