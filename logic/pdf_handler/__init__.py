"""pdf_handler: extract PDF/PPTX/Markdown, compress only prose via LLMLingua-2."""

from pdf_handler.pipeline import ProcessedDocument, process_file
from pdf_handler.segment import Segment, SegmentType

__all__ = ["ProcessedDocument", "Segment", "SegmentType", "process_file"]
