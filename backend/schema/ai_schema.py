"""Pydantic schemas for AI generation and compressed chat endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator

ProviderName = Literal["openai", "gemini", "claude", "grok", "groq"]


def _normalize_optional_strings(data: Any, fields: tuple[str, ...]) -> Any:
    """Convert blank optional string fields ('') to None so optional fields don't 422."""
    if not isinstance(data, dict):
        return data
    updated = dict(data)
    for field in fields:
        value = updated.get(field)
        if isinstance(value, str) and not value.strip():
            updated[field] = None
    return updated


class ChatMessage(BaseModel):
    """A single prior message in a multi-turn AI chat."""

    role: Literal["user", "assistant"] = Field(..., description="Message sender role.")
    content: str = Field(..., min_length=1, description="Message text content.")


class ProviderInfo(BaseModel):
    """Metadata describing a supported AI provider."""

    provider: ProviderName
    display_name: str
    default_model: str
    env_var: str
    key_prefix_hint: str
    base_url: str


class AIGenerateRequest(BaseModel):
    """Send a prompt (e.g., already compressed) directly to an AI provider."""

    prompt: str = Field(..., min_length=1, description="Prompt text to send to the AI.")
    conversation_id: Optional[int] = Field(
        default=None,
        description="Optional existing conversation ID to continue and save into.",
    )
    title: Optional[str] = Field(
        default=None,
        description="Optional title when creating a new conversation.",
    )
    provider: Optional[ProviderName] = Field(
        default=None,
        description=(
            "AI provider ('openai', 'gemini', 'claude', 'grok', or 'groq'). "
            "If omitted, auto-detected from api_key prefix (defaults to 'openai')."
        ),
    )
    model: Optional[str] = Field(
        default=None,
        description="Optional model override. Uses the provider default when omitted.",
    )
    system_prompt: Optional[str] = Field(
        default=None,
        description="Optional system instruction.",
    )
    history: List[ChatMessage] = Field(
        default_factory=list,
        description="Optional previous conversation turns.",
    )
    base_url: Optional[str] = Field(
        default=None,
        description="Optional custom base URL for OpenAI-compatible or Anthropic-compatible APIs.",
    )
    api_key: Optional[str] = Field(
        default=None,
        description="Optional API key. Falls back to the matching provider env var.",
    )
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=8192)

    @model_validator(mode="before")
    @classmethod
    def normalize_inputs(cls, data: Any) -> Any:
        data = _normalize_optional_strings(
            data, ("provider", "model", "system_prompt", "base_url", "api_key")
        )
        if isinstance(data, dict) and "prompt" not in data and "text" in data:
            data = {**data, "prompt": data["text"]}
        return data


class AIGenerateResponse(BaseModel):
    """Response from the external AI provider."""

    conversation_id: Optional[int] = None
    provider: str
    model: str
    prompt_sent: str
    response_text: str
    usage: Optional[Dict[str, Any]] = None


class CompressAndGenerateRequest(BaseModel):
    """Compress a prompt first, then send the compressed prompt to an AI provider."""

    text: str = Field(..., min_length=1, description="Original long prompt text.")
    conversation_id: Optional[int] = Field(default=None)
    title: Optional[str] = Field(default=None)
    compression_ratio: float = Field(
        default=0.5,
        ge=0.1,
        le=0.9,
        description="Target fraction of tokens to retain in [0.1, 0.9].",
    )
    provider: Optional[ProviderName] = Field(
        default=None,
        description=(
            "AI provider ('openai', 'gemini', 'claude', 'grok', or 'groq'). "
            "If omitted, auto-detected from api_key prefix."
        ),
    )
    model: Optional[str] = Field(default=None)
    system_prompt: Optional[str] = Field(default=None)
    history: List[ChatMessage] = Field(default_factory=list)
    base_url: Optional[str] = Field(default=None)
    api_key: Optional[str] = Field(default=None)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=8192)
    preserve_code: bool = Field(default=True)
    preserve_urls: bool = Field(default=True)
    protected_phrases: List[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def normalize_inputs(cls, data: Any) -> Any:
        data = _normalize_optional_strings(
            data, ("provider", "model", "system_prompt", "base_url", "api_key")
        )
        if isinstance(data, dict) and "text" not in data and "prompt" in data:
            data = {**data, "text": data["prompt"]}
        return data


class CompressAndGenerateResponse(BaseModel):
    """Combined compression metrics and AI response."""

    compression_id: Optional[int] = None
    conversation_id: Optional[int] = None
    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    reduction_percentage: float
    compressed_text: str
    provider: str
    model: str
    response_text: str
    usage: Optional[Dict[str, Any]] = None


class ChatRequest(BaseModel):
    """
    Unified chat request: always compresses `prompt` using `compression_ratio`.

    - If `api_key` is supplied (or `provider` is set and its env var exists),
      forwards the compressed prompt to that AI provider and returns the reply.
    - If no API key is supplied, still compresses the prompt and returns it
      without calling any external AI provider.
    """

    prompt: str = Field(..., min_length=1, description="User prompt to compress (and optionally send to AI).")
    conversation_id: Optional[int] = Field(
        default=None,
        description="Optional existing conversation ID to continue multi-turn chat.",
    )
    title: Optional[str] = Field(
        default=None,
        description="Optional title for a newly created conversation.",
    )
    compression_ratio: float = Field(
        default=0.5,
        ge=0.1,
        le=0.9,
        description="Target fraction of tokens to retain in [0.1, 0.9].",
    )
    api_key: Optional[str] = Field(
        default=None,
        description="Optional AI API key (OpenAI, Gemini, Claude, Grok/xAI, or Groq). Omit to compress only.",
    )
    provider: Optional[ProviderName] = Field(
        default=None,
        description=(
            "Optional AI provider ('openai', 'gemini', 'claude', 'grok', or 'groq'). "
            "Auto-detected from api_key prefix when omitted."
        ),
    )
    model: Optional[str] = Field(
        default=None,
        description="Optional model override for the selected provider.",
    )
    system_prompt: Optional[str] = Field(
        default=None,
        description="Optional system instruction passed to the AI.",
    )
    history: List[ChatMessage] = Field(
        default_factory=list,
        description="Optional prior chat messages for multi-turn conversation.",
    )
    base_url: Optional[str] = Field(
        default=None,
        description="Optional custom base URL for OpenAI-compatible or Anthropic-compatible APIs.",
    )
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=8192)
    preserve_code: bool = Field(
        default=True,
        description="Preserve fenced code blocks and inline code exactly.",
    )
    preserve_urls: bool = Field(
        default=True,
        description="Preserve HTTP/HTTPS URLs exactly.",
    )
    protected_phrases: List[str] = Field(
        default_factory=list,
        description="Optional exact phrases/identifiers to preserve during compression.",
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_inputs(cls, data: Any) -> Any:
        data = _normalize_optional_strings(
            data, ("provider", "model", "system_prompt", "base_url", "api_key")
        )
        if isinstance(data, dict) and "prompt" not in data and "text" in data:
            data = {**data, "prompt": data["text"]}
        return data


class ChatResponse(BaseModel):
    """Unified response containing compressed prompt, stats, and optional AI reply."""

    compression_id: Optional[int] = None
    conversation_id: Optional[int] = None
    original_text: str
    compressed_text: str
    original_tokens: int
    compressed_tokens: int
    tokens_saved: int
    compression_ratio: float
    target_compression_ratio: float
    reduction_percentage: float
    processing_time_seconds: float
    ai_called: bool
    provider: Optional[str] = None
    model: Optional[str] = None
    response_text: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None
    message: Optional[str] = None
