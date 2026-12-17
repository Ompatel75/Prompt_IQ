"""HTTP client helpers for forwarding prompts to external AI providers."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

from fastapi import HTTPException

_DEFAULT_MODELS: Dict[str, str] = {
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
}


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
        headers={"Content-Type": "application/json", **headers},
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


def _call_openai_compatible(
    prompt: str,
    model: str,
    api_key: str,
    system_prompt: Optional[str],
    base_url: Optional[str],
    temperature: float,
    max_tokens: int,
) -> tuple[str, Optional[Dict[str, Any]]]:
    """Call OpenAI Chat Completions (or any OpenAI-compatible endpoint)."""
    root = (base_url or "https://api.openai.com/v1").rstrip("/")
    url = f"{root}/chat/completions"

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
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


def _call_gemini(
    prompt: str,
    model: str,
    api_key: str,
    system_prompt: Optional[str],
    temperature: float,
    max_tokens: int,
) -> tuple[str, Optional[Dict[str, Any]]]:
    """Call Google Gemini generateContent REST API."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    payload: Dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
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


def _resolve_api_key(provider: str, explicit_key: Optional[str]) -> str:
    """Resolve API key from request or environment variables."""
    if explicit_key:
        return explicit_key
    env_var = "OPENAI_API_KEY" if provider == "openai" else "GEMINI_API_KEY"
    key = os.getenv(env_var)
    if not key:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Missing API key for provider '{provider}'. "
                f"Pass 'api_key' in the request or set the {env_var} environment variable."
            ),
        )
    return key


def dispatch_to_ai(
    prompt: str,
    provider: str,
    model: Optional[str],
    system_prompt: Optional[str],
    base_url: Optional[str],
    api_key: Optional[str],
    temperature: float,
    max_tokens: int,
) -> tuple[str, str, Optional[Dict[str, Any]]]:
    """Route the prompt to the configured AI provider."""
    resolved_model = model or _DEFAULT_MODELS[provider]
    resolved_key = _resolve_api_key(provider, api_key)

    if provider == "openai":
        text, usage = _call_openai_compatible(
            prompt=prompt,
            model=resolved_model,
            api_key=resolved_key,
            system_prompt=system_prompt,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    else:
        text, usage = _call_gemini(
            prompt=prompt,
            model=resolved_model,
            api_key=resolved_key,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    return resolved_model, text, usage
