"""Singleton loader for PromptCompressor."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

_LOGIC_DIR = Path(__file__).resolve().parent.parent.parent / "logic"
if str(_LOGIC_DIR) not in sys.path:
    sys.path.insert(0, str(_LOGIC_DIR))

from prompt_compressor.compressor import PromptCompressor

_compressor: Optional[PromptCompressor] = None


def get_compressor() -> PromptCompressor:
    """Return the singleton PromptCompressor instance."""
    global _compressor
    if _compressor is None:
        _compressor = PromptCompressor()
    return _compressor
