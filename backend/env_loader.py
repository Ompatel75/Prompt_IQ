"""Lightweight standard-library .env loader for local development."""

from __future__ import annotations

import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_ENV_PATH = _PROJECT_ROOT / ".env"


def is_placeholder_value(value: str | None) -> bool:
    """Return True if a secret/config value looks like an unedited template placeholder."""
    if not value:
        return True
    lower = value.strip().lower()
    if not lower:
        return True
    return (
        (lower.startswith("your_") and lower.endswith("_here"))
        or lower.startswith("replace_with_")
        or lower in {"changeme", "todo", "none", "null"}
    )


def load_env_file(env_path: Path | None = None) -> int:
    """
    Load KEY=VALUE pairs from `.env` into `os.environ` without overriding
    variables that are already set in the environment.

    Returns the number of variables loaded.
    """
    path = env_path or _DEFAULT_ENV_PATH
    if not path.is_file():
        return 0

    loaded = 0
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        # Strip optional surrounding single/double quotes.
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if not key or key in os.environ:
            continue
        os.environ[key] = value
        loaded += 1
    return loaded
