"""Shared extract -> classify -> compress -> reassemble pipeline for all file types."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from pdf_handler.compressor import SegmentCompressor
from pdf_handler.extractors import get_extractor
from pdf_handler.segment import Segment, SegmentType

_default_compressor: Optional[SegmentCompressor] = None


def _get_default_compressor() -> SegmentCompressor:
    """Return a lazily initialized shared SegmentCompressor instance."""
    global _default_compressor
    if _default_compressor is None:
        _default_compressor = SegmentCompressor()
    return _default_compressor


@dataclass
class ProcessedDocument:
    """Output of the shared multimodal document compression pipeline."""

    source_path: str
    segments: List[Segment]
    compress_rate: float

    @property
    def images(self) -> List[Segment]:
        """Return all untouched IMAGE segments in original order."""
        return [
            seg
            for seg in sorted(self.segments, key=lambda s: s.order)
            if seg.type == SegmentType.IMAGE
        ]

    @property
    def code_blocks(self) -> List[Segment]:
        """Return all untouched CODE segments in original order."""
        return [
            seg
            for seg in sorted(self.segments, key=lambda s: s.order)
            if seg.type == SegmentType.CODE
        ]

    def render_text(self) -> str:
        """
        Reassemble compressed TEXT segments and verbatim CODE segments (re-wrapped
        in their original fence + language) in original order.

        IMAGE segments are intentionally excluded because they are passed to
        multimodal LLMs separately as raw image bytes via `.images`.
        """
        parts: List[str] = []
        for seg in sorted(self.segments, key=lambda s: s.order):
            if seg.type == SegmentType.IMAGE:
                continue
            if seg.type == SegmentType.CODE:
                fence = str(seg.metadata.get("fence") or "```")
                lang = seg.language or ""
                parts.append(f"{fence}{lang}\n{seg.content}\n{fence}")
            else:
                if seg.content.strip():
                    parts.append(seg.content.strip())
        return "\n\n".join(parts)

    def token_savings_report(self) -> Dict[str, Any]:
        """Return token counts for compressed TEXT and counts of untouched CODE/IMAGE segments."""
        original_tokens = 0
        compressed_tokens = 0
        text_count = 0
        code_count = 0
        image_count = 0
        table_count = 0

        for seg in self.segments:
            if seg.type == SegmentType.TEXT:
                text_count += 1
                original_tokens += int(seg.metadata.get("original_tokens", 0))
                compressed_tokens += int(seg.metadata.get("compressed_tokens", 0))
            elif seg.type == SegmentType.CODE:
                code_count += 1
            elif seg.type == SegmentType.IMAGE:
                image_count += 1
            elif seg.type == SegmentType.TABLE:
                table_count += 1

        tokens_saved = original_tokens - compressed_tokens
        reduction_pct = (
            (tokens_saved / original_tokens) * 100.0 if original_tokens > 0 else 0.0
        )

        return {
            "source_path": self.source_path,
            "compress_rate": self.compress_rate,
            "original_tokens": original_tokens,
            "compressed_tokens": compressed_tokens,
            "tokens_saved": tokens_saved,
            "reduction_pct": round(reduction_pct, 2),
            "text_segments": text_count,
            "untouched_code_segments": code_count,
            "untouched_image_segments": image_count,
            "untouched_table_segments": table_count,
        }


def process_file(
    path: str | Path,
    compress_rate: float = 0.5,
    compressor: Optional[SegmentCompressor] = None,
) -> ProcessedDocument:
    """
    Extract, classify, selectively compress prose via LLMLingua-2, and return
    a ProcessedDocument with untouched CODE blocks and raw IMAGE bytes separated.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")

    extractor = get_extractor(file_path.suffix)
    raw_segments = extractor.extract(file_path)

    active_compressor = compressor or _get_default_compressor()
    processed_segments = active_compressor.compress_segments(
        raw_segments,
        compress_rate=compress_rate,
    )

    return ProcessedDocument(
        source_path=str(file_path),
        segments=processed_segments,
        compress_rate=compress_rate,
    )
