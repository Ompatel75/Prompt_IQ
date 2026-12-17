"""Singleton/cached Hugging Face causal language model loader and inference helper."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, PreTrainedModel


class LanguageModelManager:
    """
    Manages loading, caching, and inference for a causal language model (GPT-2 Small).

    Models are cached per (model_name, device) pair so they are loaded only once
    across the lifetime of the Python process.
    """

    _model_cache: Dict[Tuple[str, str], PreTrainedModel] = {}

    def __init__(
        self,
        model_name: str = "gpt2",
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.device = self._resolve_device(device)
        self.model = self._get_or_load_model(model_name, self.device)
        self.max_context_length = self._get_max_context_length()

    @staticmethod
    def _resolve_device(device: Optional[str]) -> torch.device:
        """Auto-detect CUDA when available unless an explicit device is requested."""
        if device is not None:
            requested = torch.device(device)
            if requested.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA device was requested, but CUDA is not available on this machine."
                )
            return requested
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @classmethod
    def _get_or_load_model(cls, model_name: str, device: torch.device) -> PreTrainedModel:
        """Load the causal LM once and cache it for reuse."""
        cache_key = (model_name, str(device))
        if cache_key not in cls._model_cache:
            model = AutoModelForCausalLM.from_pretrained(model_name)
            model.to(device)
            model.eval()
            for param in model.parameters():
                param.requires_grad_(False)
            cls._model_cache[cache_key] = model
        return cls._model_cache[cache_key]

    def _get_max_context_length(self) -> int:
        """Determine the model's maximum positional context window."""
        config = self.model.config
        return int(
            getattr(config, "n_positions", None)
            or getattr(config, "max_position_embeddings", 1024)
        )

    def get_token_log_probs(
        self,
        token_ids: List[int],
        stride: int = 512,
    ) -> List[Optional[float]]:
        """
        Compute conditional log-probabilities log P(t_i | t_0, ..., t_{i-1}) for each token.

        Token 0 has no prior context, so its entry is None.
        For sequences longer than the model's context window (1024 for GPT-2),
        a sliding window with overlap is used so long prompts are scored safely.

        Args:
            token_ids: Sequence of integer token IDs.
            stride: Step size for the sliding window on long sequences.

        Returns:
            List of log-probabilities (in nats), aligned 1:1 with `token_ids`.
        """
        seq_len = len(token_ids)
        if seq_len == 0:
            return []
        if seq_len == 1:
            return [None]

        log_probs: List[Optional[float]] = [None] * seq_len
        max_len = self.max_context_length
        effective_stride = max(1, min(stride, max_len - 1))

        with torch.inference_mode():
            prev_end = 0
            for begin in range(0, seq_len, effective_stride):
                end = min(begin + max_len, seq_len)
                # Number of new target positions whose predictions come from this window.
                target_start = 1 if begin == 0 else prev_end

                chunk_ids = torch.tensor(
                    [token_ids[begin:end]],
                    dtype=torch.long,
                    device=self.device,
                )
                outputs = self.model(input_ids=chunk_ids)
                logits = outputs.logits[0]  # (chunk_len, vocab_size)

                # logits[j] predicts chunk_ids[0, j + 1].
                if end - begin > 1:
                    shift_logits = logits[:-1, :]
                    shift_targets = chunk_ids[0, 1:]
                    chunk_log_probs = F.log_softmax(shift_logits, dim=-1)
                    gathered = chunk_log_probs.gather(
                        dim=-1, index=shift_targets.unsqueeze(-1)
                    ).squeeze(-1)

                    # Map chunk positions back to global token indices.
                    for global_pos in range(target_start, end):
                        chunk_target_idx = (global_pos - begin) - 1
                        log_probs[global_pos] = float(gathered[chunk_target_idx].item())

                prev_end = end
                if end == seq_len:
                    break

        return log_probs
