"""Repository functions to persist and reload ProcessedDocument objects."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from logic.pdf_handler.pipeline import ProcessedDocument
from logic.pdf_handler.segment import Segment, SegmentType

from .models import Document, SegmentRecord

_EXT_TO_FILE_TYPE: Dict[str, str] = {
    ".pdf": "pdf",
    ".pptx": "pptx",
    ".md": "md",
    ".markdown": "md",
}


def _infer_file_type(source_path: str) -> str:
    """Map a document path's extension to canonical file_type ('pdf' | 'pptx' | 'md')."""
    suffix = Path(source_path).suffix.lower()
    if suffix in _EXT_TO_FILE_TYPE:
        return _EXT_TO_FILE_TYPE[suffix]
    cleaned = suffix.lstrip(".")
    return cleaned or "unknown"


def _to_segment_record(seg: Segment) -> SegmentRecord:
    """Convert an in-memory Segment dataclass to a SegmentRecord ORM row."""
    seg_type = seg.type.value.lower()  # 'text' | 'code' | 'image' | 'table'
    meta: Dict[str, Any] = dict(seg.metadata) if seg.metadata else {}

    if seg.type == SegmentType.IMAGE:
        content: Optional[str] = None
        language: Optional[str] = None
        image_data: Optional[bytes] = (
            bytes(seg.image_bytes) if seg.image_bytes is not None else None
        )
        image_format: Optional[str] = seg.image_format
        # Preserve unresolved placeholder text in metadata so DB `content` stays NULL.
        if image_data is None and seg.content and "placeholder" not in meta:
            meta["placeholder"] = seg.content
    elif seg.type == SegmentType.CODE:
        content = seg.content
        language = seg.language
        image_data = None
        image_format = None
    else:
        content = seg.content
        language = None
        image_data = None
        image_format = None

    return SegmentRecord(
        type=seg_type,
        seg_order=seg.order,
        source=seg.source or None,
        content=content,
        language=language,
        image_data=image_data,
        image_format=image_format,
        seg_metadata=meta if meta else None,
    )


def _to_segment_dataclass(record: SegmentRecord) -> Segment:
    """Reconstruct an in-memory Segment dataclass from a SegmentRecord ORM row."""
    seg_type = SegmentType(record.type.upper())
    meta: Dict[str, Any] = dict(record.seg_metadata) if record.seg_metadata else {}

    if seg_type == SegmentType.IMAGE:
        image_bytes = bytes(record.image_data) if record.image_data is not None else None
        content = "" if image_bytes is not None else str(meta.get("placeholder", ""))
    else:
        image_bytes = None
        content = record.content or ""

    return Segment(
        type=seg_type,
        content=content,
        order=record.seg_order,
        source=record.source or "",
        language=record.language,
        image_bytes=image_bytes,
        image_format=record.image_format,
        metadata=meta,
    )


def save_processed_document(
    doc: ProcessedDocument,
    session: Session,
    filename_override: Optional[str] = None,
) -> Document:
    """
    Persist a ProcessedDocument and all its ordered Segment items in SQL.

    Does not mutate `Segment` or `ProcessedDocument` class definitions.
    """
    report = doc.token_savings_report()
    has_text = report["text_segments"] > 0
    stored_filename = filename_override or doc.source_path

    db_doc = Document(
        filename=stored_filename,
        file_type=_infer_file_type(stored_filename),
        original_tokens=report["original_tokens"] if has_text else None,
        compressed_tokens=report["compressed_tokens"] if has_text else None,
        segments=[
            _to_segment_record(seg)
            for seg in sorted(doc.segments, key=lambda s: s.order)
        ],
    )
    session.add(db_doc)
    session.commit()
    session.refresh(db_doc)
    return db_doc


def load_document(
    document_id: int,
    session: Session,
) -> ProcessedDocument:
    """
    Reload a ProcessedDocument and its ordered Segment list from SQL by document ID.

    Raises:
        LookupError: If no document with `document_id` exists.
    """
    db_doc = session.get(Document, document_id)
    if db_doc is None:
        raise LookupError(f"Document with id={document_id} not found.")

    records = session.scalars(
        select(SegmentRecord)
        .where(SegmentRecord.document_id == document_id)
        .order_by(SegmentRecord.seg_order.asc(), SegmentRecord.id.asc())
    ).all()

    segments: List[Segment] = [_to_segment_dataclass(rec) for rec in records]

    compress_rate = 0.5
    for seg in segments:
        if "compress_rate" in seg.metadata:
            compress_rate = float(seg.metadata["compress_rate"])
            break

    loaded = ProcessedDocument(
        source_path=db_doc.filename,
        segments=segments,
        compress_rate=compress_rate,
    )
    loaded.db_id = db_doc.id  # type: ignore[attr-defined]
    return loaded
