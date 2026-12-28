"""API endpoint for uploading and compressing PDF, PPTX, and Markdown files."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, UploadFile

from backend.schema.file_schema import FileCompressResponse
from backend.services.file_service import process_uploaded_file

router = APIRouter(prefix="/files", tags=["Files"])


@router.post("/compress", response_model=FileCompressResponse)
async def compress_uploaded_file(
    file: UploadFile = File(
        ...,
        description="PDF (.pdf), PowerPoint (.pptx), or Markdown (.md, .markdown) file.",
    ),
    compress_rate: float = Form(
        default=0.5,
        ge=0.1,
        le=0.9,
        description="Target fraction of prose tokens to retain (0.1 to 0.9). Code blocks and images are untouched.",
    ),
) -> FileCompressResponse:
    """Upload a document, compress only prose via LLMLingua-2, and return untouched code and images."""
    result = await process_uploaded_file(upload=file, compress_rate=compress_rate)
    return FileCompressResponse(**result)
