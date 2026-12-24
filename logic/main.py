"""CLI entrypoint for the LLMLingua-2 Prompt Compression Engine."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly as `python main.py` from `logic/` or `python logic/main.py` from root.
_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from prompt_compressor.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
