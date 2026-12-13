"""HTTP security, request-size enforcement, and correlation middleware."""

from __future__ import annotations

import re
from uuid import uuid4

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from domainweave.core.logging import reset_correlation_context, set_correlation_context

_SAFE_CORR_RE = re.compile(r"[^A-Za-z0-9_.:-]")


class CorrelationIdMiddleware:
    """Attach X-Request-ID correlation headers and bind logging ContextVar per request."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        raw_id = headers.get(b"x-request-id")
        corr_id = ""
        if raw_id is not None:
            cleaned = _SAFE_CORR_RE.sub("", raw_id.decode("latin-1", errors="ignore"))[:64]
            corr_id = cleaned
        if not corr_id:
            corr_id = str(uuid4())

        scope.setdefault("state", {})["correlation_id"] = corr_id
        token = set_correlation_context(request_id=corr_id)

        async def _send_with_correlation(message: Message) -> None:
            if message.get("type") == "http.response.start":
                resp_headers = list(message.get("headers", []))
                resp_headers.append((b"x-request-id", corr_id.encode("ascii")))
                message["headers"] = resp_headers
            await send(message)

        try:
            await self._app(scope, receive, _send_with_correlation)
        finally:
            reset_correlation_context(token)


class RequestSizeLimitMiddleware:
    """Reject HTTP requests whose declared or streamed body exceeds max_bytes."""

    def __init__(self, app: ASGIApp, *, max_bytes: int) -> None:
        self._app = app
        self._max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        # Fast-path check on declared Content-Length header
        headers = dict(scope.get("headers", []))
        raw_cl = headers.get(b"content-length")
        if raw_cl is not None:
            try:
                if int(raw_cl.decode("ascii")) > self._max_bytes:
                    await self._send_413(send)
                    return
            except ValueError:
                pass

        # Streaming check on actual body chunks (handles chunked / missing Content-Length)
        total_received = 0
        exceeded = False

        async def _guarded_receive() -> Message:
            nonlocal total_received, exceeded
            message = await receive()
            if message.get("type") == "http.request":
                body = message.get("body", b"")
                total_received += len(body)
                if total_received > self._max_bytes:
                    exceeded = True
                    raise _PayloadLimitExceeded()
            return message

        try:
            await self._app(scope, _guarded_receive, send)
        except _PayloadLimitExceeded:
            if exceeded:
                await self._send_413(send)

    @staticmethod
    async def _send_413(send: Send) -> None:
        resp = JSONResponse(
            status_code=413,
            content={
                "error_code": "PAYLOAD_TOO_LARGE",
                "detail": "Request payload exceeds maximum allowed size.",
            },
        )
        await resp({"type": "http"}, _empty_receive, send)


class _PayloadLimitExceeded(Exception):
    """Internal control-flow signal when streamed request bytes exceed max_bytes."""


async def _empty_receive() -> Message:
    return {"type": "http.request", "body": b"", "more_body": False}
