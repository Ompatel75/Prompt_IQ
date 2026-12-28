"""Unified SQLAlchemy engine and session factory for backend (auth + documents)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from .models import Base

DEFAULT_SQLITE_PATH = Path(__file__).resolve().parent.parent / "data" / "app.db"
DEFAULT_DB_URL = f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}"


def resolve_db_url(db_url: Optional[str] = None) -> str:
    """
    Resolve the single unified database URL with precedence:
        1. Explicit `db_url` argument
        2. `DATABASE_URL` environment variable
        3. `PDF_HANDLER_DB_URL` environment variable (legacy alias)
        4. `AUTH_DB_PATH` environment variable (legacy SQLite path alias)
        5. Default local SQLite file: `backend/data/app.db`
    """
    if db_url and db_url.strip():
        return db_url.strip()

    for env_var in ("DATABASE_URL", "PDF_HANDLER_DB_URL"):
        env_val = os.getenv(env_var, "").strip()
        if env_val:
            return env_val

    auth_path = os.getenv("AUTH_DB_PATH", "").strip()
    if auth_path:
        return f"sqlite:///{Path(auth_path).as_posix()}"

    return DEFAULT_DB_URL


def resolve_sqlite_path(db_url: Optional[str] = None) -> Path:
    """Return the filesystem Path when the resolved DB URL is SQLite."""
    url = resolve_db_url(db_url)
    if url.startswith("sqlite:///"):
        raw = url[len("sqlite:///") :]
        return Path(raw)
    return DEFAULT_SQLITE_PATH


def get_engine(db_url: Optional[str] = None) -> Engine:
    """
    Create a SQLAlchemy Engine for PostgreSQL or SQLite.

    For SQLite connections, automatically creates the parent directory and
    enables `PRAGMA foreign_keys=ON`, `journal_mode=WAL`, and `busy_timeout`.
    """
    url = resolve_db_url(db_url)
    is_sqlite = url.startswith("sqlite")

    if is_sqlite and url.startswith("sqlite:///") and not url.endswith(":memory:"):
        sqlite_path = Path(url[len("sqlite:///") :])
        sqlite_path.parent.mkdir(parents=True, exist_ok=True)

    connect_args = {"check_same_thread": False} if is_sqlite else {}
    engine = create_engine(
        url,
        connect_args=connect_args,
        pool_pre_ping=not is_sqlite,
        future=True,
    )

    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _configure_sqlite(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA busy_timeout=5000;")
            cursor.close()

    return engine


def get_session(
    db_url: Optional[str] = None,
    engine: Optional[Engine] = None,
) -> Session:
    """Create and return a new SQLAlchemy Session."""
    active_engine = engine if engine is not None else get_engine(db_url)
    session_factory = sessionmaker(
        bind=active_engine,
        autoflush=False,
        expire_on_commit=False,
        future=True,
    )
    return session_factory()


def init_db(db_url: Optional[str] = None, engine: Optional[Engine] = None) -> Engine:
    """Ensure all unified backend tables (auth + documents) exist."""
    active_engine = engine if engine is not None else get_engine(db_url)
    Base.metadata.create_all(active_engine)
    return active_engine
