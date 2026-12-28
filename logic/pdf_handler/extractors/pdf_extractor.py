"""PDF extractor using PyMuPDF (fitz)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Set

import fitz

from pdf_handler.code_detector import split_text_into_segments
from pdf_handler.extractors.base import BaseExtractor
from pdf_handler.segment import Segment, SegmentType

logger = logging.getLogger(__name__)


class PDFExtractor(BaseExtractor):
    """
    Extracts prose, code blocks, and embedded raw images from PDF files.

    Per page:
    - Extracts page text and classifies it through `split_text_into_segments()`.
    - Extracts embedded images via `page.get_images(full=True)` and
      `doc.extract_image(xref)`, wrapping each image in try/except so a single
      corrupt or unsupported image never crashes the entire file.
    """

    extensions: Set[str] = {".pdf"}

    def extract(self, file_path: str | Path) -> List[Segment]:
        path = Path(file_path)
        segments: List[Segment] = []
        order = 0

        with fitz.open(path) as doc:
            for page_idx, page in enumerate(doc, start=1):
                source = f"{path.name}#page-{page_idx}"

                page_text = page.get_text("text") or ""
                if page_text.strip():
                    text_segments = split_text_into_segments(
                        raw_text=page_text,
                        source=source,
                        start_order=order,
                    )
                    for seg in text_segments:
                        seg.metadata.setdefault("page", page_idx)
                    segments.extend(text_segments)
                    order += len(text_segments)

                seen_xrefs: set[int] = set()
                try:
                    images = page.get_images(full=True)
                except Exception as exc:
                    logger.warning("Failed to list images on %s: %s", source, exc)
                    continue

                for img_info in images:
                    try:
                        xref = int(img_info[0])
                        if xref in seen_xrefs:
                            continue
                        seen_xrefs.add(xref)
                        extracted = doc.extract_image(xref)
                        raw_bytes = extracted.get("image")
                        if not raw_bytes:
                            continue
                        segments.append(
                            Segment(
                                type=SegmentType.IMAGE,
                                content="",
                                order=order,
                                source=source,
                                image_bytes=bytes(raw_bytes),
                                image_format=str(extracted.get("ext", "bin")).lower(),
                                metadata={
                                    "page": page_idx,
                                    "xref": xref,
                                    "width": extracted.get("width"),
                                    "height": extracted.get("height"),
                                },
                            )
                        )
                        order += 1
                    except Exception as exc:
                        logger.warning(
                            "Skipping unreadable image on %s (img_info=%r): %s",
                            source,
                            img_info,
                            exc,
                        )

        return segments
