"""PPTX extractor using python-pptx."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Set

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from pdf_handler.code_detector import split_text_into_segments
from pdf_handler.extractors.base import BaseExtractor
from pdf_handler.segment import Segment, SegmentType

logger = logging.getLogger(__name__)


class PPTXExtractor(BaseExtractor):
    """
    Extracts slide text frames, speaker notes, tables, and raw PICTURE image blobs
    from PowerPoint (`.pptx`) files.
    """

    extensions: Set[str] = {".pptx"}

    def extract(self, file_path: str | Path) -> List[Segment]:
        path = Path(file_path)
        presentation = Presentation(str(path))
        segments: List[Segment] = []
        order = 0

        for slide_idx, slide in enumerate(presentation.slides, start=1):
            source = f"{path.name}#slide-{slide_idx}"

            for shape in slide.shapes:
                if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                    try:
                        img = shape.image
                        segments.append(
                            Segment(
                                type=SegmentType.IMAGE,
                                content="",
                                order=order,
                                source=source,
                                image_bytes=bytes(img.blob),
                                image_format=str(img.ext or "bin").lower(),
                                metadata={
                                    "slide": slide_idx,
                                    "shape_name": getattr(shape, "name", None),
                                },
                            )
                        )
                        order += 1
                    except Exception as exc:
                        logger.warning(
                            "Skipping unreadable picture on %s: %s", source, exc
                        )
                elif getattr(shape, "has_table", False):
                    rows = [
                        " | ".join(cell.text.strip() for cell in row.cells)
                        for row in shape.table.rows
                    ]
                    table_text = "\n".join(rows).strip()
                    if table_text:
                        segments.append(
                            Segment(
                                type=SegmentType.TABLE,
                                content=table_text,
                                order=order,
                                source=source,
                                metadata={"slide": slide_idx},
                            )
                        )
                        order += 1
                elif getattr(shape, "has_text_frame", False):
                    text = shape.text_frame.text or ""
                    if text.strip():
                        text_segments = split_text_into_segments(
                            raw_text=text,
                            source=source,
                            start_order=order,
                        )
                        for seg in text_segments:
                            seg.metadata.setdefault("slide", slide_idx)
                        segments.extend(text_segments)
                        order += len(text_segments)

            # Speaker notes go through the exact same code_detector pipeline.
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
                notes_text = slide.notes_slide.notes_text_frame.text or ""
                if notes_text.strip():
                    notes_source = f"{source}#notes"
                    note_segments = split_text_into_segments(
                        raw_text=notes_text,
                        source=notes_source,
                        start_order=order,
                    )
                    for seg in note_segments:
                        seg.metadata.setdefault("slide", slide_idx)
                        seg.metadata["is_speaker_note"] = True
                    segments.extend(note_segments)
                    order += len(note_segments)

        return segments
