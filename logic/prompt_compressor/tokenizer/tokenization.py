"""Tokenization utilities built on Hugging Face Transformers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from transformers import AutoTokenizer, PreTrainedTokenizerBase


@dataclass(frozen=True)
class TokenizationResult:
    """Container for tokenized text and basic metadata."""

    text: str
    token_ids: List[int]
    tokens: List[str]
    token_count: int


class PromptTokenizer:
    """
    Wrapper around a Hugging Face tokenizer (default: GPT-2 Small).

    Caches loaded tokenizers by model name so repeated calls do not reload
    vocabulary files from disk.
    """

    _tokenizer_cache: Dict[str, PreTrainedTokenizerBase] = {}

    def __init__(self, model_name: str = "gpt2") -> None:
        self.model_name = model_name
        self.tokenizer = self._get_or_load_tokenizer(model_name)

    @classmethod
    def _get_or_load_tokenizer(cls, model_name: str) -> PreTrainedTokenizerBase:
        """Load and cache the Hugging Face tokenizer."""
        if model_name not in cls._tokenizer_cache:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            # GPT-2 has no default pad token; using eos_token keeps batching safe if needed.
            if tokenizer.pad_token is None and tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
            cls._tokenizer_cache[model_name] = tokenizer
        return cls._tokenizer_cache[model_name]

    @property
    def special_token_ids(self) -> set[int]:
        """Return the set of special token IDs recognized by this tokenizer."""
        return set(self.tokenizer.all_special_ids)

    def is_special_token(self, token_id: int) -> bool:
        """Check whether a token ID is a special token (e.g., BOS/EOS/PAD)."""
        return token_id in self.special_token_ids

    def tokenize(self, text: str) -> TokenizationResult:
        """
        Convert input text into token IDs, readable token strings, and a count.

        Args:
            text: Input prompt text.

        Returns:
            TokenizationResult with token IDs, token strings, and token count.
        """
        if not isinstance(text, str):
            raise TypeError(f"Expected 'text' to be a str, got {type(text).__name__}.")

        if not text or not text.strip():
            return TokenizationResult(text=text, token_ids=[], tokens=[], token_count=0)

        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            return_attention_mask=False,
        )
        token_ids: List[int] = list(encoded["input_ids"])
        tokens: List[str] = self.tokenizer.convert_ids_to_tokens(token_ids)
        return TokenizationResult(
            text=text,
            token_ids=token_ids,
            tokens=tokens,
            token_count=len(token_ids),
        )

    def count_tokens(self, text: str) -> int:
        """Return the number of tokens in the given text."""
        return self.tokenize(text).token_count

    def decode(
        self,
        token_ids: List[int],
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        """
        Decode a sequence of token IDs back into a string.

        Args:
            token_ids: Ordered list of token IDs to decode.
            clean_up_tokenization_spaces: Whether Hugging Face should clean up
                extra spaces around punctuation.

        Returns:
            Decoded string.
        """
        if not token_ids:
            return ""
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
        )

    def decode_single_token(self, token_id: int) -> str:
        """Decode a single token ID to its text fragment (preserving leading space)."""
        return self.tokenizer.decode([token_id], skip_special_tokens=False)
