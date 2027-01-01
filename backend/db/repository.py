"""Repository functions for persisting documents, compressed prompts, and AI chats."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from logic.pdf_handler.pipeline import ProcessedDocument
from logic.pdf_handler.segment import Segment, SegmentType

from .models import (
    ChatConversation,
    ChatMessageRecord,
    Document,
    PromptCompression,
    SegmentRecord,
)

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


def _derive_title(text: str, max_len: int = 80) -> str:
    """Create a concise conversation title from the first prompt line."""
    first_line = " ".join((text or "").strip().splitlines()[:1]).strip()
    if not first_line:
        return "Untitled Chat"
    if len(first_line) <= max_len:
        return first_line
    return first_line[: max_len - 3].rstrip() + "..."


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


# ---------------------------------------------------------------------------
# Document / segment repository
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Prompt compression history repository
# ---------------------------------------------------------------------------

def save_prompt_compression(
    session: Session,
    *,
    original_text: str,
    compressed_text: str,
    original_tokens: int,
    compressed_tokens: int,
    compression_ratio: float,
    target_compression_ratio: float,
    reduction_percentage: float,
    processing_time_seconds: float,
    source_endpoint: str = "/compress",
    user_id: Optional[int] = None,
    preservation_options: Optional[Dict[str, Any]] = None,
) -> PromptCompression:
    """Save a prompt compression operation and its statistics."""
    record = PromptCompression(
        user_id=user_id,
        original_text=original_text,
        compressed_text=compressed_text,
        original_tokens=int(original_tokens),
        compressed_tokens=int(compressed_tokens),
        tokens_saved=int(original_tokens) - int(compressed_tokens),
        compression_ratio=float(compression_ratio),
        target_compression_ratio=float(target_compression_ratio),
        reduction_percentage=float(reduction_percentage),
        processing_time_seconds=float(processing_time_seconds),
        source_endpoint=source_endpoint,
        preservation_options=preservation_options,
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


def list_prompt_compressions(
    session: Session,
    *,
    user_id: Optional[int] = None,
    limit: int = 50,
    offset: int = 0,
) -> List[PromptCompression]:
    """List saved prompt compressions scoped strictly to `user_id` (or anonymous if None)."""
    stmt = select(PromptCompression)
    if user_id is None:
        stmt = stmt.where(PromptCompression.user_id.is_(None))
    else:
        stmt = stmt.where(PromptCompression.user_id == user_id)
    stmt = (
        stmt.order_by(PromptCompression.created_at.desc(), PromptCompression.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(session.scalars(stmt).all())


def get_prompt_compression(
    session: Session,
    compression_id: int,
    user_id: Optional[int] = None,
) -> Optional[PromptCompression]:
    """Fetch a single saved compression scoped to `user_id` (or anonymous if None)."""
    stmt = select(PromptCompression).where(PromptCompression.id == compression_id)
    if user_id is None:
        stmt = stmt.where(PromptCompression.user_id.is_(None))
    else:
        stmt = stmt.where(PromptCompression.user_id == user_id)
    return session.scalars(stmt).first()


def delete_prompt_compression(
    session: Session,
    compression_id: int,
    user_id: Optional[int] = None,
) -> bool:
    """Delete a saved compression if owned by `user_id` (or anonymous if None)."""
    record = get_prompt_compression(session, compression_id, user_id=user_id)
    if record is None:
        return False
    session.delete(record)
    session.commit()
    return True


# ---------------------------------------------------------------------------
# AI chat history repository
# ---------------------------------------------------------------------------

def get_or_create_conversation(
    session: Session,
    *,
    conversation_id: Optional[int] = None,
    user_id: Optional[int] = None,
    title: Optional[str] = None,
    initial_prompt: str = "",
    provider: Optional[str] = None,
    model: Optional[str] = None,
    system_prompt: Optional[str] = None,
) -> ChatConversation:
    """
    Fetch an existing conversation owned by `user_id` (or anonymous if None),
    or create a new one when `conversation_id` is omitted.

    Raises:
        LookupError: If `conversation_id` was provided but does not exist or is not owned by the caller.
    """
    if conversation_id is not None:
        convo = get_chat_conversation(session, conversation_id, user_id=user_id)
        if convo is None:
            raise LookupError(f"Conversation with id={conversation_id} not found.")
        if provider:
            convo.provider = provider
        if model:
            convo.model = model
        if system_prompt is not None and not convo.system_prompt:
            convo.system_prompt = system_prompt
        convo.updated_at = datetime.now(timezone.utc)
        session.commit()
        session.refresh(convo)
        return convo

    convo = ChatConversation(
        user_id=user_id,
        title=(title.strip() if title and title.strip() else _derive_title(initial_prompt)),
        provider=provider,
        model=model,
        system_prompt=system_prompt,
    )
    session.add(convo)
    session.commit()
    session.refresh(convo)
    return convo


def save_chat_exchange(
    session: Session,
    *,
    conversation: ChatConversation,
    original_prompt: str,
    compressed_prompt: Optional[str] = None,
    original_tokens: Optional[int] = None,
    compressed_tokens: Optional[int] = None,
    tokens_saved: Optional[int] = None,
    compression_ratio: Optional[float] = None,
    reduction_percentage: Optional[float] = None,
    ai_called: bool = False,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    response_text: Optional[str] = None,
    usage: Optional[Dict[str, Any]] = None,
) -> tuple[ChatMessageRecord, Optional[ChatMessageRecord]]:
    """Save a user prompt turn and optional assistant reply inside `conversation`."""
    user_msg = ChatMessageRecord(
        conversation_id=conversation.id,
        role="user",
        original_content=original_prompt,
        compressed_content=compressed_prompt,
        original_tokens=original_tokens,
        compressed_tokens=compressed_tokens,
        tokens_saved=tokens_saved,
        compression_ratio=compression_ratio,
        reduction_percentage=reduction_percentage,
        ai_called=1 if ai_called else 0,
        provider=provider,
        model=model,
        usage=None,
    )
    session.add(user_msg)

    assistant_msg: Optional[ChatMessageRecord] = None
    if ai_called and response_text is not None:
        assistant_msg = ChatMessageRecord(
            conversation_id=conversation.id,
            role="assistant",
            original_content=response_text,
            compressed_content=None,
            ai_called=1,
            provider=provider,
            model=model,
            usage=usage,
        )
        session.add(assistant_msg)

    if provider:
        conversation.provider = provider
    if model:
        conversation.model = model
    conversation.updated_at = datetime.now(timezone.utc)

    session.commit()
    session.refresh(user_msg)
    if assistant_msg is not None:
        session.refresh(assistant_msg)
    return user_msg, assistant_msg


def get_conversation_history_for_ai(
    session: Session,
    conversation_id: int,
    user_id: Optional[int] = None,
) -> List[Dict[str, str]]:
    """Return prior turns as role/content dicts (using compressed content for user turns)."""
    convo = get_chat_conversation(session, conversation_id, user_id=user_id)
    if convo is None:
        return []
    messages = session.scalars(
        select(ChatMessageRecord)
        .where(ChatMessageRecord.conversation_id == conversation_id)
        .order_by(ChatMessageRecord.id.asc())
    ).all()
    return [
        {
            "role": msg.role,
            "content": (
                msg.compressed_content
                if msg.role == "user" and msg.compressed_content
                else msg.original_content
            ),
        }
        for msg in messages
    ]


def list_chat_conversations(
    session: Session,
    *,
    user_id: Optional[int] = None,
    limit: int = 50,
    offset: int = 0,
) -> List[tuple[ChatConversation, int]]:
    """List saved conversations with their message counts, newest updated first."""
    msg_count = func.count(ChatMessageRecord.id).label("message_count")
    stmt = (
        select(ChatConversation, msg_count)
        .outerjoin(
            ChatMessageRecord,
            ChatMessageRecord.conversation_id == ChatConversation.id,
        )
        .group_by(ChatConversation.id)
    )
    if user_id is None:
        stmt = stmt.where(ChatConversation.user_id.is_(None))
    else:
        stmt = stmt.where(ChatConversation.user_id == user_id)
    stmt = (
        stmt.order_by(ChatConversation.updated_at.desc(), ChatConversation.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return [(row[0], int(row[1])) for row in session.execute(stmt).all()]


def get_chat_conversation(
    session: Session,
    conversation_id: int,
    user_id: Optional[int] = None,
) -> Optional[ChatConversation]:
    """Fetch a single conversation owned by `user_id` (or anonymous if None)."""
    stmt = select(ChatConversation).where(ChatConversation.id == conversation_id)
    if user_id is None:
        stmt = stmt.where(ChatConversation.user_id.is_(None))
    else:
        stmt = stmt.where(ChatConversation.user_id == user_id)
    return session.scalars(stmt).first()


def get_chat_conversation_with_messages(
    session: Session,
    conversation_id: int,
    user_id: Optional[int] = None,
) -> Optional[tuple[ChatConversation, List[ChatMessageRecord]]]:
    """Fetch a conversation and all its ordered messages."""
    convo = get_chat_conversation(session, conversation_id, user_id=user_id)
    if convo is None:
        return None
    messages = list(
        session.scalars(
            select(ChatMessageRecord)
            .where(ChatMessageRecord.conversation_id == conversation_id)
            .order_by(ChatMessageRecord.id.asc())
        ).all()
    )
    return convo, messages


def delete_chat_conversation(
    session: Session,
    conversation_id: int,
    user_id: Optional[int] = None,
) -> bool:
    """Delete a conversation (and cascade-delete its messages) if owned by caller."""
    convo = get_chat_conversation(session, conversation_id, user_id=user_id)
    if convo is None:
        return False
    session.delete(convo)
    session.commit()
    return True
