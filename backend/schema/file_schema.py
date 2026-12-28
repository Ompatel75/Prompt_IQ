"""Pydantic schemas for file upload and multimodal compression endpoints."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class ExtractedImageInfo(BaseModel):
    """Untouched raw image metadata and base64 bytes extracted from a document."""

    order: int
    source: str
    image_format: Optional[str] = None
    size_bytes: int = 0
    resolved: bool = True
    placeholder: Optional[str] = None
    data_base64: Optional[str] = Field(
        default=None,
        description="Base64-encoded untouched raw image bytes for multimodal LLM input.",
    )


class ExtractedCodeBlockInfo(BaseModel):
    """Untouched code block extracted verbatim from a document."""

    order: int
    source: str
    language: Optional[str] = None
    content: str


class FileCompressResponse(BaseModel):
    """Response returned by POST /files/compress."""

    document_id: Optional[int] = None
    filename: str
    compressed_text: str
    original_tokens: int
    compressed_tokens: int
    tokens_saved: int
    reduction_pct: float
    compress_rate: float
    text_segments: int
    untouched_code_segments: int
    untouched_image_segments: int
    untouched_table_segments: int
    code_blocks: List[ExtractedCodeBlockInfo]
    images: List[ExtractedImageInfo]
