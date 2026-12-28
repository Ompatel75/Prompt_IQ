"""HTTP client helpers for forwarding compressed prompts to external AI providers.

Supports:
- openai (OpenAI GPT models, or any OpenAI-compatible endpoint via base_url)
- gemini (Google Gemini REST API)
- claude (Anthropic Messages API)
- grok   (xAI Grok API - OpenAI-compatible)
- groq   (Groq Cloud API - OpenAI-compatible)
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence

from fastapi import HTTPException

from backend.env_loader import is_placeholder_value
from backend.schema.ai_schema import ChatMessage

PROVIDER_CONFIG: Dict[str, Dict[str, Any]] = {
    "openai": {
        "display_name": "OpenAI",
        "default_model": "gpt-4o-mini",
        "env_vars": ("OPENAI_API_KEY",),
        "key_prefix_hint": "sk-...",
        "base_url": "https://api.openai.com/v1",
        "protocol": "openai_compatible",
    },
    "gemini": {
        "display_name": "Google Gemini",
        "default_model": "gemini-2.5-flash",
        "env_vars": ("GEMINI_API_KEY",),
        "key_prefix_hint": "AIza...",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "protocol": "gemini",
    },
    "claude": {
        "display_name": "Anthropic Claude",
        "default_model": "claude-3-5-sonnet-latest",
        "env_vars": ("ANTHROPIC_API_KEY", "CLAUDE_API_KEY"),
        "key_prefix_hint": "sk-ant-...",
        "base_url": "https://api.anthropic.com",
        "protocol": "claude",
    },
    "grok": {
        "display_name": "xAI Grok",
        "default_model": "grok-3-mini",
        "env_vars": ("XAI_API_KEY", "GROK_API_KEY"),
        "key_prefix_hint": "xai-...",
        "base_url": "https://api.x.ai/v1",
        "protocol": "openai_compatible",
    },
    "groq": {
        "display_name": "Groq Cloud",
        "default_model": "llama-3.3-70b-versatile",
        "env_vars": ("GROQ_API_KEY",),
        "key_prefix_hint": "gsk_...",
        "base_url": "https://api.groq.com/openai/v1",
        "protocol": "openai_compatible",
    },
}

_ANTHROPIC_VERSION = "2023-06-01"


def list_supported_providers() -> List[Dict[str, str]]:
    """Return metadata for all supported AI providers."""
    return [
        {
            "provider": name,
            "display_name": cfg["display_name"],
            "default_model": cfg["default_model"],
            "env_var": cfg["env_vars"][0],
            "key_prefix_hint": cfg["key_prefix_hint"],
            "base_url": cfg["base_url"],
        }
        for name, cfg in PROVIDER_CONFIG.items()
    ]


def detect_provider_from_key(api_key: Optional[str]) -> Optional[str]:
    """Infer provider from common API key prefixes."""
    if not api_key:
        return None
    cleaned = api_key.strip()
    if cleaned.startswith("sk-ant-"):
        return "claude"
    if cleaned.startswith("AIza"):
        return "gemini"
    if cleaned.startswith("xai-"):
        return "grok"
    if cleaned.startswith("gsk_"):
        return "groq"
    if cleaned.startswith("sk-"):
        return "openai"
    return None


def _get_env_api_key(provider: str) -> Optional[str]:
    """Look up an environment variable API key, ignoring unedited placeholders."""
    cfg = PROVIDER_CONFIG[provider]
    for env_var in cfg["env_vars"]:
        value = os.getenv(env_var)
        if value and not is_placeholder_value(value):
            return value.strip()
    return None


def resolve_provider_and_key(
    provider: Optional[str],
    api_key: Optional[str],
    allow_missing: bool = False,
) -> tuple[Optional[str], Optional[str]]:
    """
    Resolve the effective (provider, api_key) pair.

    When `allow_missing=True` (used by `/ai/chat`), returns `(None, None)` if
    no key was supplied and no env key matches the requested provider.
    """
    cleaned_key = api_key.strip() if api_key and api_key.strip() else None

    if provider is not None and provider not in PROVIDER_CONFIG:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported provider '{provider}'. "
                f"Expected one of: {', '.join(PROVIDER_CONFIG.keys())}."
            ),
        )

    if cleaned_key:
        resolved_provider = provider or detect_provider_from_key(cleaned_key)
        if resolved_provider is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Could not auto-detect AI provider from api_key prefix. "
                    "Please specify 'provider' as one of: "
                    f"{', '.join(PROVIDER_CONFIG.keys())}."
                ),
            )
        return resolved_provider, cleaned_key

    # No explicit API key passed: only fall back to env var when provider is known.
    if provider is not None:
        env_key = _get_env_api_key(provider)
        if env_key:
            return provider, env_key
        if allow_missing:
            return None, None
        env_names = " or ".join(PROVIDER_CONFIG[provider]["env_vars"])
        raise HTTPException(
            status_code=400,
            detail=(
                f"Missing API key for provider '{provider}'. "
                f"Pass 'api_key' in the request or set {env_names}."
            ),
        )

    if allow_missing:
        return None, None

    # Legacy fallback for strict endpoints when neither provider nor api_key was provided.
    for candidate in PROVIDER_CONFIG:
        env_key = _get_env_api_key(candidate)
        if env_key:
            return candidate, env_key

    raise HTTPException(
        status_code=400,
        detail=(
            "Missing API key. Pass 'api_key' (and optionally 'provider') in the "
            "request, or set OPENAI_API_KEY, GEMINI_API_KEY, ANTHROPIC_API_KEY, "
            "XAI_API_KEY, or GROQ_API_KEY."
        ),
    )


def _post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout_seconds: float = 60.0,
) -> Dict[str, Any]:
    """Perform an HTTP POST with JSON body using Python's standard library."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url=url,
        data=body,
        headers={
            "Content-Type": "application/json",
            # Avoid Cloudflare 403 Error 1010 blocks on xAI Grok and Groq Cloud.
            "User-Agent": "PromptCompandor/0.3",
            **headers,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise HTTPException(
            status_code=exc.code,
            detail=f"AI provider returned HTTP {exc.code}: {error_body}",
        ) from exc
    except urllib.error.URLError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to reach AI provider: {exc.reason}",
        ) from exc


def _normalize_history(history: Optional[Sequence[ChatMessage | Dict[str, str]]]) -> List[Dict[str, str]]:
    """Normalize Pydantic ChatMessage objects or plain dicts to role/content dicts."""
    normalized: List[Dict[str, str]] = []
    for item in history or ():
        if isinstance(item, ChatMessage):
            normalized.append({"role": item.role, "content": item.content})
        else:
            normalized.append({"role": str(item["role"]), "content": str(item["content"])})
    return normalized


def _call_openai_compatible(
    prompt: str,
    model: str,
    api_key: str,
    default_base_url: str,
    system_prompt: Optional[str],
    history: List[Dict[str, str]],
    base_url: Optional[str],
    temperature: float,
    max_tokens: int,
) -> tuple[str, Optional[Dict[str, Any]]]:
    """Call OpenAI, xAI Grok, Groq Cloud, or any OpenAI-compatible Chat Completions API."""
    root = (base_url or default_base_url).rstrip("/")
    url = f"{root}/chat/completions"

    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history)
    messages.append({"role": "user", "content": prompt})

    data = _post_json(
        url=url,
        payload={
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        headers={"Authorization": f"Bearer {api_key}"},
    )
    choices = data.get("choices") or []
    if not choices:
        raise HTTPException(status_code=502, detail="AI provider returned no choices.")
    text = choices[0].get("message", {}).get("content", "")
    return text, data.get("usage")


def _call_claude(
    prompt: str,
    model: str,
    api_key: str,
    default_base_url: str,
    system_prompt: Optional[str],
    history: List[Dict[str, str]],
    base_url: Optional[str],
    temperature: float,
    max_tokens: int,
) -> tuple[str, Optional[Dict[str, Any]]]:
    """Call Anthropic Claude Messages REST API."""
    root = (base_url or default_base_url).rstrip("/")
    url = f"{root}/v1/messages"

    messages = [*history, {"role": "user", "content": prompt}]
    payload: Dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": messages,
    }
    if system_prompt:
        payload["system"] = system_prompt

    data = _post_json(
        url=url,
        payload=payload,
        headers={
            "x-api-key": api_key,
            "anthropic-version": _ANTHROPIC_VERSION,
        },
    )
    blocks = data.get("content") or []
    text = "".join(
        block.get("text", "")
        for block in blocks
        if isinstance(block, dict) and block.get("type") == "text"
    )
    if not text and not blocks:
        raise HTTPException(status_code=502, detail="Claude returned no content.")
    return text, data.get("usage")


def _call_gemini(
    prompt: str,
    model: str,
    api_key: str,
    default_base_url: str,
    system_prompt: Optional[str],
    history: List[Dict[str, str]],
    base_url: Optional[str],
    temperature: float,
    max_tokens: int,
) -> tuple[str, Optional[Dict[str, Any]]]:
    """Call Google Gemini generateContent REST API."""
    root = (base_url or default_base_url).rstrip("/")
    url = f"{root}/models/{model}:generateContent?key={api_key}"

    contents = [
        {
            "role": "model" if msg["role"] == "assistant" else "user",
            "parts": [{"text": msg["content"]}],
        }
        for msg in history
    ]
    contents.append({"role": "user", "parts": [{"text": prompt}]})

    payload: Dict[str, Any] = {
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
    }
    if system_prompt:
        payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

    data = _post_json(url=url, payload=payload, headers={})
    candidates = data.get("candidates") or []
    if not candidates:
        raise HTTPException(status_code=502, detail="Gemini returned no candidates.")
    parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(part.get("text", "") for part in parts)
    return text, data.get("usageMetadata")


def dispatch_to_ai(
    prompt: str,
    provider: Optional[str],
    model: Optional[str],
    system_prompt: Optional[str],
    base_url: Optional[str],
    api_key: Optional[str],
    temperature: float,
    max_tokens: int,
    history: Optional[Sequence[ChatMessage | Dict[str, str]]] = None,
) -> tuple[str, str, str, Optional[Dict[str, Any]]]:
    """
    Route the prompt to the configured (or auto-detected) AI provider.

    Returns:
        (resolved_provider, resolved_model, response_text, usage)
    """
    resolved_provider, resolved_key = resolve_provider_and_key(
        provider=provider,
        api_key=api_key,
        allow_missing=False,
    )
    assert resolved_provider is not None and resolved_key is not None

    cfg = PROVIDER_CONFIG[resolved_provider]
    resolved_model = model or cfg["default_model"]
    normalized_history = _normalize_history(history)
    protocol = cfg["protocol"]

    if protocol == "openai_compatible":
        text, usage = _call_openai_compatible(
            prompt=prompt,
            model=resolved_model,
            api_key=resolved_key,
            default_base_url=cfg["base_url"],
            system_prompt=system_prompt,
            history=normalized_history,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    elif protocol == "claude":
        text, usage = _call_claude(
            prompt=prompt,
            model=resolved_model,
            api_key=resolved_key,
            default_base_url=cfg["base_url"],
            system_prompt=system_prompt,
            history=normalized_history,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    else:
        text, usage = _call_gemini(
            prompt=prompt,
            model=resolved_model,
            api_key=resolved_key,
            default_base_url=cfg["base_url"],
            system_prompt=system_prompt,
            history=normalized_history,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    return resolved_provider, resolved_model, text, usage
