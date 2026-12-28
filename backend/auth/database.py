"""SQLite connection helper pointing at the unified backend database."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from backend.auth.config import get_auth_settings
from backend.db.engine import init_db


def _open_connection(db_path: Path) -> sqlite3.Connection:
    """Open a hardened SQLite connection with WAL mode and foreign keys enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(
        str(db_path),
        timeout=30.0,
        isolation_level=None,  # explicit transaction control
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


@contextmanager
def get_db_connection(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a transactional SQLite connection and always close it cleanly."""
    resolved_path = db_path or get_auth_settings().sqlite_db_path
    conn = _open_connection(resolved_path)
    try:
        yield conn
    finally:
        conn.close()


def init_auth_db(db_path: Path | None = None) -> Path:
    """Initialize all unified backend tables (auth + documents) in the same database."""
    resolved_path = db_path or get_auth_settings().sqlite_db_path
    init_db(db_url=f"sqlite:///{resolved_path.as_posix()}")
    return resolved_path
