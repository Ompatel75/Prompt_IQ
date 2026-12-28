"""Selective LLMLingua-2 segment compressor.

Only segments where `segment.is_compressible()` is True (`SegmentType.TEXT`) are
passed to LLMLingua-2. All `CODE`, `IMAGE`, and `TABLE` segments are returned as
the EXACT SAME object reference — completely untouched and not even re-copied.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import tiktoken
import torch

from pdf_handler.segment import Segment

DEFAULT_MODEL_NAME = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
DEFAULT_ENCODING = "cl100k_base"


def _resolve_device(device: str = "auto") -> str:
    normalized = device.strip().lower()
    if normalized == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if normalized in {"cpu", "cuda"}:
        if normalized == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available on this machine.")
        return normalized
    raise ValueError(f"Invalid device '{device}'. Expected 'auto', 'cpu', or 'cuda'.")


def _default_llmlingua_factory(model_name: str, device: str) -> Any:
    """Instantiate Microsoft's official LLMLingua-2 PromptCompressor."""
    from llmlingua import PromptCompressor

    return PromptCompressor(
        model_name=model_name,
        device_map=device,
        use_llmlingua2=True,
    )


class SegmentCompressor:
    """
    Wraps `llmlingua.PromptCompressor(use_llmlingua2=True)` to compress only
    `SegmentType.TEXT` segments while leaving `CODE`, `IMAGE`, and `TABLE`
    segments completely untouched (same object identity, byte-for-byte identical).
    """

    _model_cache: Dict[Tuple[str, str], Any] = {}
    _lock = threading.Lock()

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = "auto",
        compressor: Optional[Any] = None,
        compressor_factory: Optional[Callable[[str, str], Any]] = None,
        encoding_name: str = DEFAULT_ENCODING,
        min_tokens_to_compress: int = 8,
    ) -> None:
        self.model_name = model_name
        self.device = _resolve_device(device)
        self._compressor = compressor
        self._factory = compressor_factory or _default_llmlingua_factory
        self._encoding = tiktoken.get_encoding(encoding_name)
        self.encoding_name = encoding_name
        self.min_tokens_to_compress = min_tokens_to_compress

    def count_tokens(self, text: str) -> int:
        """Count approximate tokens using tiktoken (`cl100k_base` by default)."""
        if not text:
            return 0
        return len(self._encoding.encode(text, disallowed_special=()))

    def _get_compressor(self) -> Any:
        """Lazily load and cache the LLMLingua-2 model once per (model_name, device)."""
        if self._compressor is not None:
            return self._compressor
        cache_key = (self.model_name, self.device)
        with self._lock:
            if cache_key not in self._model_cache:
                self._model_cache[cache_key] = self._factory(self.model_name, self.device)
            self._compressor = self._model_cache[cache_key]
        return self._compressor

    def compress_segments(
        self,
        segments: Sequence[Segment],
        compress_rate: float = 0.5,
    ) -> List[Segment]:
        """
        Compress only compressible (`TEXT`) segments.

        Non-compressible segments (`CODE`, `IMAGE`, `TABLE`) are skipped and
        appended as the exact original Segment object (not re-copied or modified).

        Records `original_tokens` and `compressed_tokens` in `metadata` for
        every compressed `TEXT` segment.
        """
        if not (0.0 < compress_rate <= 1.0):
            raise ValueError(
                f"compress_rate must be in (0.0, 1.0], got {compress_rate}."
            )

        output: List[Segment] = []
        for seg in segments:
            # HARD RULE: never touch or even re-copy CODE, IMAGE, or TABLE segments.
            if not seg.is_compressible():
                output.append(seg)
                continue

            original_text = seg.content
            orig_tokens = self.count_tokens(original_text)

            if (
                not original_text.strip()
                or compress_rate >= 1.0
                or orig_tokens < self.min_tokens_to_compress
            ):
                new_meta = {
                    **seg.metadata,
                    "original_tokens": orig_tokens,
                    "compressed_tokens": orig_tokens,
                    "compressed": False,
                    "compress_rate": compress_rate,
                }
                output.append(
                    Segment(
                        type=seg.type,
                        content=original_text,
                        order=seg.order,
                        source=seg.source,
                        language=seg.language,
                        image_bytes=seg.image_bytes,
                        image_format=seg.image_format,
                        metadata=new_meta,
                    )
                )
                continue

            compressor = self._get_compressor()
            raw_res = compressor.compress_prompt(
                original_text,
                rate=compress_rate,
                force_tokens=["\n", "?"],
            )
            compressed_text = (
                raw_res["compressed_prompt"]
                if isinstance(raw_res, dict)
                else str(raw_res)
            ).strip()
            comp_tokens = self.count_tokens(compressed_text)

            new_meta = {
                **seg.metadata,
                "original_tokens": orig_tokens,
                "compressed_tokens": comp_tokens,
                "compressed": True,
                "compress_rate": compress_rate,
            }
            output.append(
                Segment(
                    type=seg.type,
                    content=compressed_text,
                    order=seg.order,
                    source=seg.source,
                    language=seg.language,
                    image_bytes=seg.image_bytes,
                    image_format=seg.image_format,
                    metadata=new_meta,
                )
            )

        return output
