"""Service helper for handling uploaded PDF, PPTX, and Markdown files."""

from __future__ import annotations

import base64
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import HTTPException, UploadFile, status

from backend.db import get_session, init_db, save_processed_document
from logic.pdf_handler.compressor import SegmentCompressor
from logic.pdf_handler.extractors import get_extractor
from logic.pdf_handler.pipeline import process_file

_MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB safety limit
_segment_compressor: Optional[SegmentCompressor] = None


def get_segment_compressor() -> SegmentCompressor:
    """Return a cached SegmentCompressor singleton (reuses loaded LLMLingua-2 model)."""
    global _segment_compressor
    if _segment_compressor is None:
        _segment_compressor = SegmentCompressor()
    return _segment_compressor


async def process_uploaded_file(
    upload: UploadFile,
    compress_rate: float = 0.5,
) -> Dict[str, Any]:
    """
    Validate an uploaded PDF/PPTX/Markdown file, run the shared `logic.pdf_handler`
    pipeline on a temporary file, and return compressed prose alongside
    untouched code blocks and base64-encoded raw image bytes.
    """
    filename = Path(upload.filename or "").name
    suffix = Path(filename).suffix.lower()
    if not filename or not suffix:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename and extension (.pdf, .pptx, .md, .markdown).",
        )

    try:
        # Validate extension before reading/writing large payloads.
        get_extractor(suffix)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    data = await upload.read()
    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    if len(data) > _MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Uploaded file exceeds the {_MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )

    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            temp_path = Path(tmp.name)

        doc = process_file(
            temp_path,
            compress_rate=compress_rate,
            compressor=get_segment_compressor(),
        )
        init_db()
        db_session = get_session()
        try:
            saved_doc = save_processed_document(
                doc,
                db_session,
                filename_override=filename,
            )
            document_id: Optional[int] = saved_doc.id
        finally:
            db_session.close()
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)

    report = doc.token_savings_report()
    images = [
        {
            "order": seg.order,
            "source": seg.source,
            "image_format": seg.image_format,
            "size_bytes": len(seg.image_bytes) if seg.image_bytes else 0,
            "resolved": bool(seg.metadata.get("resolved", seg.image_bytes is not None)),
            "placeholder": seg.metadata.get("placeholder"),
            "data_base64": (
                base64.b64encode(seg.image_bytes).decode("ascii")
                if seg.image_bytes
                else None
            ),
        }
        for seg in doc.images
    ]
    code_blocks = [
        {
            "order": seg.order,
            "source": seg.source,
            "language": seg.language,
            "content": seg.content,
        }
        for seg in doc.code_blocks
    ]

    return {
        "document_id": document_id,
        "filename": filename,
        "compressed_text": doc.render_text(),
        "original_tokens": report["original_tokens"],
        "compressed_tokens": report["compressed_tokens"],
        "tokens_saved": report["tokens_saved"],
        "reduction_pct": report["reduction_pct"],
        "compress_rate": report["compress_rate"],
        "text_segments": report["text_segments"],
        "untouched_code_segments": report["untouched_code_segments"],
        "untouched_image_segments": report["untouched_image_segments"],
        "untouched_table_segments": report["untouched_table_segments"],
        "code_blocks": code_blocks,
        "images": images,
    }
