"""ASGI middleware for gracefully handling unescaped control chars and quotes in JSON bodies."""

from __future__ import annotations

import json
import re
from typing import Any, Awaitable, Callable

Scope = dict[str, Any]
Message = dict[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

# Known request field names used to identify real JSON string boundaries
# when repairing unescaped double quotes inside pasted prompt text.
_KNOWN_KEYS = (
    "text",
    "prompt",
    "compression_ratio",
    "api_key",
    "provider",
    "model",
    "system_prompt",
    "history",
    "base_url",
    "temperature",
    "max_tokens",
    "preserve_code",
    "preserve_urls",
    "protected_phrases",
    "email",
    "username",
    "password",
    "refresh_token",
    "current_password",
    "new_password",
)

_KEYS_ALTERNATION = "|".join(re.escape(k) for k in _KNOWN_KEYS)
# Matches the opening of a text/prompt field value up to its quote.
_PROMPT_FIELD_START_RE = re.compile(r'"(?:text|prompt)"\s*:\s*"')
# Matches the genuine closing quote of a text/prompt field: followed either by
# `, "<known_key>":` or by the closing `}` of the JSON object.
_FIELD_END_LOOKAHEAD_RE = re.compile(
    rf'\s*(?:,\s*"(?:{_KEYS_ALTERNATION})"\s*:|\}}\s*$)'
)


def _repair_unescaped_quotes_in_prompt(text: str) -> str | None:
    """
    Attempt to escape unescaped double quotes inside a pasted `"text"` or `"prompt"`
    JSON string (e.g., Python snippets like `f"profile:{user_id}"` pasted into Swagger UI).

    Returns the repaired JSON string if it parses into a dict, otherwise None.
    """
    match = _PROMPT_FIELD_START_RE.search(text)
    if not match:
        return None

    value_start = match.end()
    # Find the rightmost genuine closing quote before either `}` or `, "<known_key>":`.
    closing_idx: int | None = None
    for idx in range(value_start, len(text)):
        if text[idx] != '"':
            continue
        # Skip already-escaped quotes.
        backslashes = 0
        scan = idx - 1
        while scan >= value_start and text[scan] == "\\":
            backslashes += 1
            scan -= 1
        if backslashes % 2 == 1:
            continue
        if _FIELD_END_LOOKAHEAD_RE.match(text, idx + 1):
            closing_idx = idx
            # Keep scanning in case an earlier match occurred inside prompt prose,
            # though prefer the first real field boundary if followed by known key.
            if text[idx + 1 :].lstrip().startswith(","):
                break

    if closing_idx is None:
        return None

    inner = text[value_start:closing_idx]
    repaired_chars: list[str] = []
    i = 0
    while i < len(inner):
        ch = inner[i]
        if ch == "\\" and i + 1 < len(inner):
            # Preserve existing escape sequences.
            repaired_chars.append(ch)
            repaired_chars.append(inner[i + 1])
            i += 2
            continue
        if ch == '"':
            repaired_chars.append('\\"')
        else:
            repaired_chars.append(ch)
        i += 1

    candidate = text[:value_start] + "".join(repaired_chars) + text[closing_idx:]
    try:
        parsed = json.loads(candidate, strict=False)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    return json.dumps(parsed)


async def _send_json_error(
    send: Send,
    status_code: int,
    detail: str,
    error_ctx: dict[str, Any],
) -> None:
    """Send a structured FastAPI-style JSON error response."""
    payload = json.dumps(
        {
            "detail": [
                {
                    "type": "json_invalid",
                    "loc": ["body"],
                    "msg": detail,
                    "ctx": error_ctx,
                }
            ]
        }
    ).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status_code,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode("latin-1")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": payload})


class LenientJSONControlCharMiddleware:
    """
    Re-encode JSON request bodies containing raw control characters (such as
    literal newlines or tabs) or unescaped double quotes inside `"text"`/`"prompt"`
    values pasted directly into Swagger UI / Postman into strict valid JSON.

    Strictly valid JSON passes through untouched. Genuinely malformed JSON
    returns a clear 422 error showing the exact line and column.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http" or scope.get("method") not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return

        headers = scope.get("headers") or []
        content_type = ""
        for key, value in headers:
            if key.lower() == b"content-type":
                content_type = value.decode("latin-1").lower()
                break

        if "application/json" not in content_type:
            await self.app(scope, receive, send)
            return

        body_parts: list[bytes] = []
        more_body = True
        while more_body:
            message = await receive()
            if message.get("type") == "http.disconnect":
                return
            body_parts.append(message.get("body", b""))
            more_body = bool(message.get("more_body", False))

        raw_body = b"".join(body_parts)
        final_body = raw_body
        updated_headers = headers

        if raw_body:
            try:
                text = raw_body.decode("utf-8")
            except UnicodeDecodeError:
                text = ""

            if text:
                try:
                    json.loads(text)
                except json.JSONDecodeError as strict_exc:
                    repaired_json: str | None = None

                    # 1. Try standard lenient parse (allows raw \n, \r, \t inside strings).
                    try:
                        parsed = json.loads(text, strict=False)
                        repaired_json = json.dumps(parsed)
                    except json.JSONDecodeError as lenient_exc:
                        # 2. Try repairing unescaped double quotes inside `"text"`/`"prompt"`.
                        repaired_json = _repair_unescaped_quotes_in_prompt(text)
                        if repaired_json is None:
                            await _send_json_error(
                                send=send,
                                status_code=422,
                                detail=(
                                    f"Invalid JSON at line {lenient_exc.lineno}, column {lenient_exc.colno}: "
                                    f"{lenient_exc.msg}. If your prompt contains double quotes (e.g. inside code), "
                                    "escape them as \\\" or send the request from a script/JSON serializer."
                                ),
                                error_ctx={
                                    "error": lenient_exc.msg,
                                    "lineno": lenient_exc.lineno,
                                    "colno": lenient_exc.colno,
                                },
                            )
                            return

                    final_body = repaired_json.encode("utf-8")
                    updated_headers = [
                        (k, v) for k, v in headers if k.lower() != b"content-length"
                    ]
                    updated_headers.append(
                        (b"content-length", str(len(final_body)).encode("latin-1"))
                    )

        new_scope = dict(scope)
        new_scope["headers"] = updated_headers
        body_sent = False

        async def replay_receive() -> Message:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": final_body, "more_body": False}
            return {"type": "http.disconnect"}

        await self.app(new_scope, replay_receive, send)
