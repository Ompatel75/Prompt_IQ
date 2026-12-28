"""Abstract base extractor defining the shared interface for all file types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Set

from pdf_handler.segment import Segment


class BaseExtractor(ABC):
    """Base class for all document extractors feeding into the shared pipeline."""

    extensions: Set[str] = set()

    @abstractmethod
    def extract(self, file_path: str | Path) -> List[Segment]:
        """
        Extract ordered Segment objects from `file_path`.

        Implementations must return raw TEXT, CODE, IMAGE (with raw bytes),
        and optional TABLE segments without running compression.
        """
