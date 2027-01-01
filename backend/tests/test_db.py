"""Tests for the unified backend/db layer (auth + documents/segments in one database)."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from backend.db import (
    Document,
    SegmentRecord,
    get_engine,
    get_session,
    load_document,
    save_processed_document,
)
from logic.pdf_handler import ProcessedDocument, Segment, SegmentType

_ALEMBIC_INI = Path(__file__).resolve().parent.parent / "alembic.ini"


def _run_migrations(db_path: Path) -> str:
    db_url = f"sqlite:///{db_path.as_posix()}"
    cfg = Config(str(_ALEMBIC_INI))
    cfg.set_main_option("sqlalchemy.url", db_url)
    with patch.dict(os.environ, {"DATABASE_URL": db_url}, clear=False):
        command.upgrade(cfg, "head")
    return db_url


def test_unified_alembic_migration_creates_all_six_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "unified.db"
    db_url = _run_migrations(db_path)

    conn = sqlite3.connect(str(db_path))
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'alembic_%'"
            ).fetchall()
        }
        assert tables == {
            "users",
            "refresh_tokens",
            "revoked_access_tokens",
            "login_attempts",
            "documents",
            "segments",
            "prompt_compressions",
            "chat_conversations",
            "chat_messages",
        }

        doc_cols = {row[1] for row in conn.execute("PRAGMA table_info(documents)").fetchall()}
        assert doc_cols == {
            "id",
            "filename",
            "file_type",
            "original_tokens",
            "compressed_tokens",
            "created_at",
        }

        seg_cols = {row[1] for row in conn.execute("PRAGMA table_info(segments)").fetchall()}
        assert seg_cols == {
            "id",
            "document_id",
            "type",
            "seg_order",
            "source",
            "content",
            "language",
            "image_data",
            "image_format",
            "metadata",
        }

        seg_indexes = {
            row[1] for row in conn.execute("PRAGMA index_list(segments)").fetchall()
        }
        assert "ix_segments_document_id" in seg_indexes
        assert "ix_segments_type" in seg_indexes
    finally:
        conn.close()

    # CHECK constraint & ON DELETE CASCADE
    engine = get_engine(db_url)
    session = get_session(engine=engine)
    try:
        bad_doc = Document(filename="bad.pdf", file_type="pdf")
        session.add(bad_doc)
        session.flush()
        session.add(SegmentRecord(document_id=bad_doc.id, type="invalid", seg_order=0))
        with pytest.raises(IntegrityError):
            session.flush()
        session.rollback()

        good_doc = Document(
            filename="cascade.pdf",
            file_type="pdf",
            segments=[SegmentRecord(type="text", seg_order=0, content="hello")],
        )
        session.add(good_doc)
        session.commit()
        doc_id = good_doc.id

        session.execute(text("DELETE FROM documents WHERE id = :id"), {"id": doc_id})
        session.commit()
        remaining = session.execute(
            text("SELECT COUNT(*) FROM segments WHERE document_id = :id"),
            {"id": doc_id},
        ).scalar_one()
        assert remaining == 0
    finally:
        session.close()
        engine.dispose()


def test_save_and_load_round_trip_preserves_every_field(tmp_path: Path) -> None:
    db_path = tmp_path / "roundtrip.db"
    db_url = _run_migrations(db_path)

    raw_code = "def fetch(uid: str) -> dict:\n    return {'id': uid}  # exact!\n"
    raw_image = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xde\xad\xbe\xef"

    original_doc = ProcessedDocument(
        source_path="architecture_guide.pdf",
        compress_rate=0.5,
        segments=[
            Segment(
                type=SegmentType.TEXT,
                content="Compressed summary prose.",
                order=0,
                source="page_1",
                metadata={"original_tokens": 42, "compressed_tokens": 20, "compress_rate": 0.5},
            ),
            Segment(
                type=SegmentType.CODE,
                content=raw_code,
                order=1,
                source="page_1",
                language="python",
                metadata={"fenced": True, "fence": "```"},
            ),
            Segment(
                type=SegmentType.IMAGE,
                content="",
                order=2,
                source="page_2",
                image_bytes=raw_image,
                image_format="png",
                metadata={"page": 2, "width": 120, "height": 80},
            ),
        ],
    )

    engine = get_engine(db_url)
    session = get_session(engine=engine)
    try:
        saved = save_processed_document(original_doc, session)
        assert saved.id is not None
        assert saved.file_type == "pdf"
        assert saved.original_tokens == 42
        assert saved.compressed_tokens == 20

        img_row = next(s for s in saved.segments if s.type == "image")
        assert img_row.content is None
        assert img_row.image_data == raw_image

        reloaded = load_document(saved.id, session)
        assert reloaded.db_id == saved.id  # type: ignore[attr-defined]
        assert len(reloaded.segments) == 3
        assert [s.order for s in reloaded.segments] == [0, 1, 2]
        assert reloaded.segments[1].content == raw_code
        assert reloaded.segments[1].language == "python"
        assert reloaded.segments[2].image_bytes == raw_image
        assert reloaded.segments[2].image_format == "png"
    finally:
        session.close()
        engine.dispose()
