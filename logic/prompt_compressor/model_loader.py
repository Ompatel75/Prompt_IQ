"""Singleton model loader and CUDA/CPU device management for LLMLingua-2."""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, Optional, Tuple

import torch

DEFAULT_MODEL_NAME = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
VALID_DEVICES = {"auto", "cpu", "cuda"}


class ModelLoadError(RuntimeError):
    """Raised when the LLMLingua-2 model fails to initialize."""


class CudaOOMError(RuntimeError):
    """Raised when CUDA runs out of VRAM while loading or running the model."""


def is_cuda_oom_error(exc: BaseException) -> bool:
    """Return True if an exception indicates a CUDA out-of-memory condition."""
    if hasattr(torch.cuda, "OutOfMemoryError") and isinstance(
        exc, torch.cuda.OutOfMemoryError
    ):
        return True
    message = str(exc).lower()
    return "out of memory" in message and "cuda" in message


def resolve_device(device: str = "auto") -> str:
    """
    Resolve the requested compute device ('auto', 'cuda', or 'cpu').

    Args:
        device: One of 'auto', 'cuda', or 'cpu'.

    Returns:
        Resolved device string ('cuda' or 'cpu').

    Raises:
        ValueError: If `device` is not a valid option.
        RuntimeError: If 'cuda' was explicitly requested but CUDA is unavailable.
    """
    if not isinstance(device, str):
        raise ValueError(f"device must be a string ('auto', 'cuda', or 'cpu'), got {device!r}.")

    normalized = device.strip().lower()
    if normalized not in VALID_DEVICES:
        raise ValueError(
            f"Invalid device '{device}'. Expected one of {sorted(VALID_DEVICES)}."
        )

    if normalized == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    if normalized == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA device was explicitly requested, but CUDA is not available in this "
            "Python environment. Install a CUDA-enabled PyTorch build or pass device='cpu'."
        )

    return normalized


def _default_compressor_factory(model_name: str, device: str) -> Any:
    """Instantiate Microsoft's official LLMLingua-2 PromptCompressor."""
    try:
        from llmlingua import PromptCompressor
    except ImportError as exc:
        raise ModelLoadError(
            "The 'llmlingua' package is not installed. Run: pip install llmlingua"
        ) from exc

    return PromptCompressor(
        model_name=model_name,
        device_map=device,
        use_llmlingua2=True,
    )


class LLMLinguaModelLoader:
    """
    Loads and caches the LLMLingua-2 PromptCompressor once per (model_name, device).

    First-time execution downloads the model weights from Hugging Face Hub
    (~700 MB for the default BERT-based multilingual model). Subsequent runs
    reuse the local Hugging Face cache.

    Never silently substitutes a different compression algorithm if loading fails.
    """

    _cache: Dict[Tuple[str, str], Any] = {}
    _lock = threading.Lock()

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = "auto",
        compressor_factory: Optional[Callable[[str, str], Any]] = None,
    ) -> None:
        self.model_name = model_name
        self.requested_device = device
        self.resolved_device = resolve_device(device)
        self._factory = compressor_factory or _default_compressor_factory

    def load(self) -> Any:
        """
        Return the cached LLMLingua-2 compressor instance, loading it once if needed.

        Raises:
            CudaOOMError: If GPU memory is exhausted during model initialization.
            ModelLoadError: If model download or initialization fails.
        """
        cache_key = (self.model_name, self.resolved_device)
        with self._lock:
            if cache_key in self._cache:
                return self._cache[cache_key]

            try:
                compressor = self._factory(self.model_name, self.resolved_device)
            except ModelLoadError:
                raise
            except Exception as exc:
                if is_cuda_oom_error(exc):
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    raise CudaOOMError(
                        f"CUDA out of memory while loading '{self.model_name}'. "
                        "Close GPU-heavy applications or retry with device='cpu'."
                    ) from exc
                raise ModelLoadError(
                    f"Failed to load LLMLingua-2 model '{self.model_name}' on "
                    f"device '{self.resolved_device}'. Note: the model must be downloaded "
                    f"from Hugging Face on first run. Original error: {exc}"
                ) from exc

            self._cache[cache_key] = compressor
            return compressor

    @classmethod
    def clear_cache(cls) -> None:
        """Clear the in-process model cache (primarily useful in unit tests)."""
        with cls._lock:
            cls._cache.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
