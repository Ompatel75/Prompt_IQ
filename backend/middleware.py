"""ASGI middleware for gracefully handling unescaped control characters in JSON bodies."""

from __future__ import annotations

import json
from typing import Any, Awaitable, Callable

Scope = dict[str, Any]
Message = dict[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


async def _send_json_error(send: Send, status_code: int, detail: str, error_ctx: dict[str, Any]) -> None:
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
    literal newlines or tabs pasted into Swagger UI / Postman) into valid JSON.

    Strictly valid JSON passes through untouched. If parsing still fails after
    allowing raw control characters (for example, unescaped double quotes inside
    a pasted code snippet), responds with a clear 422 message showing the exact
    line/column and how to fix it.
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
                    if "control character" in strict_exc.msg.lower():
                        try:
                            parsed = json.loads(text, strict=False)
                        except json.JSONDecodeError as lenient_exc:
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

                        final_body = json.dumps(parsed).encode("utf-8")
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
