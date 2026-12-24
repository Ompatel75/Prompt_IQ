"""Token counting utilities using tiktoken (cl100k_base, approximate)."""

from __future__ import annotations

from typing import Dict

import tiktoken

DEFAULT_ENCODING = "cl100k_base"


class TokenCounter:
    """
    Counts tokens using `tiktoken` (`cl100k_base` by default).

    IMPORTANT: Token counts produced by `cl100k_base` are **approximate** and
    are explicitly labelled as such. Different LLMs use different tokenizers,
    so exact billing counts for a specific target model may differ slightly.
    Always use the same `TokenCounter` instance for both original and
    compressed prompts so reduction ratios remain internally consistent.
    """

    _encoding_cache: Dict[str, tiktoken.Encoding] = {}

    def __init__(self, encoding_name: str = DEFAULT_ENCODING) -> None:
        self.encoding_name = encoding_name
        self.encoding = self._get_encoding(encoding_name)
        self.is_approximate: bool = True
        self.method_label: str = f"tiktoken:{encoding_name} (approximate)"

    @classmethod
    def _get_encoding(cls, encoding_name: str) -> tiktoken.Encoding:
        """Load and cache the requested tiktoken encoding."""
        if encoding_name not in cls._encoding_cache:
            cls._encoding_cache[encoding_name] = tiktoken.get_encoding(encoding_name)
        return cls._encoding_cache[encoding_name]

    def count(self, text: str) -> int:
        """
        Count tokens in `text`.

        Args:
            text: Input string to tokenize.

        Returns:
            Approximate integer token count.
        """
        if not isinstance(text, str):
            raise TypeError(f"Expected 'text' to be a str, got {type(text).__name__}.")
        if not text:
            return 0
        # disallowed_special=() prevents crashes if prompts contain literal
        # special-token strings such as "<|endoftext|>".
        return len(self.encoding.encode(text, disallowed_special=()))

    @staticmethod
    def count_words(text: str) -> int:
        """Count whitespace-separated words in `text`."""
        if not text:
            return 0
        return len(text.split())

    @staticmethod
    def count_chars(text: str) -> int:
        """Count characters in `text`."""
        return len(text)
