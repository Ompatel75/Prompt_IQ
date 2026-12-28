"""Extractor registry and extension-based lookup."""

from __future__ import annotations

from typing import List

from pdf_handler.extractors.base import BaseExtractor
from pdf_handler.extractors.md_extractor import MarkdownExtractor
from pdf_handler.extractors.pdf_extractor import PDFExtractor
from pdf_handler.extractors.pptx_extractor import PPTXExtractor

REGISTRY: List[BaseExtractor] = [
    PDFExtractor(),
    PPTXExtractor(),
    MarkdownExtractor(),
]


def get_extractor(extension: str) -> BaseExtractor:
    """
    Return the registered extractor matching `extension`.

    Raises:
        ValueError: If no extractor is registered for the extension.
    """
    normalized = extension.strip().lower()
    if normalized and not normalized.startswith("."):
        normalized = f".{normalized}"

    for extractor in REGISTRY:
        if normalized in extractor.extensions:
            return extractor

    supported = sorted(ext for extractor in REGISTRY for ext in extractor.extensions)
    raise ValueError(
        f"Unsupported file extension '{extension}'. "
        f"Supported extensions: {', '.join(supported)}."
    )
