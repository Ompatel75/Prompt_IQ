"""logic.pdf_handler: extract PDF/PPTX/Markdown, compress only prose via LLMLingua-2."""

from .pipeline import ProcessedDocument, process_file
from .segment import Segment, SegmentType

__all__ = ["ProcessedDocument", "Segment", "SegmentType", "process_file"]
