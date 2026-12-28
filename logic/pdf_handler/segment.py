"""Segment data model for multimodal document extraction and selective compression."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


class SegmentType(str, Enum):
    """Logical content type of an extracted document segment."""

    TEXT = "TEXT"
    CODE = "CODE"
    IMAGE = "IMAGE"
    TABLE = "TABLE"


@dataclass
class Segment:
    """
    Represents a single ordered chunk extracted from a PDF, PPTX, or Markdown file.

    Only `SegmentType.TEXT` segments are eligible for LLM prompt compression.
    `CODE`, `IMAGE`, and `TABLE` segments are passed through completely unchanged.
    """

    type: SegmentType
    content: str = ""
    order: int = 0
    source: str = ""
    language: Optional[str] = None
    image_bytes: Optional[bytes] = None
    image_format: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_compressible(self) -> bool:
        """Return True ONLY for plain prose TEXT segments."""
        return self.type == SegmentType.TEXT
