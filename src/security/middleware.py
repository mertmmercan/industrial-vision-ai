"""Pure-ASGI security middlewares (no BaseHTTPMiddleware, so streaming is not buffered)."""

from __future__ import annotations

import uuid

from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class BodySizeLimitMiddleware:
    """Reject request bodies above ``max_bytes`` before they are parsed.

    Checks Content-Length up front and also counts streamed (chunked) bytes.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    await _plain(send, 400, b"Invalid Content-Length")
                    return
                if declared < 0:
                    await _plain(send, 400, b"Invalid Content-Length")
                    return
                if declared > self.max_bytes:
                    await _plain(send, 413, b"Request body too large")
                    return

        received = 0
        response_started = False

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    # FastAPI re-raises HTTPException from body parsing unchanged.
                    raise HTTPException(status_code=413, detail="Request body too large")
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except HTTPException as exc:
            if exc.status_code != 413 or response_started:
                raise
            await _plain(send, 413, b"Request body too large")


class PreAuthGateMiddleware:
    """Reject obviously unauthenticated API requests before their body is read.

    FastAPI parses multipart bodies *before* it runs dependencies, so without this gate an
    unauthenticated client (even one already blocked with 429) still makes the server receive and
    spool every upload. Here, before any body byte is read:
      * clients over the failed-auth limit get 429,
      * requests with a missing or malformed key get 401 (and count as a failure).
    Well-formed keys pass through; the full check (hash, expiry, revocation, scope) stays in the
    route dependency.

    The rejected body is drained and discarded (no multipart parsing, no temp files) before replying:
    closing while the client is still sending makes the OS reset the connection, and the client would
    see "connection reset" instead of the 401/429. Install it *inside* BodySizeLimitMiddleware so the
    drain is bounded by the same size limit.
    """

    def __init__(self, app: ASGIApp, failures, is_well_formed, header: bytes = b"x-api-key",
                 path_prefix: str = "/api/") -> None:
        self.app = app
        self.failures = failures            # RateLimiter shared with the route dependency
        self.is_well_formed = is_well_formed
        self.header = header
        self.path_prefix = path_prefix

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (scope["type"] != "http" or not scope.get("path", "").startswith(self.path_prefix)
                or scope.get("method") == "OPTIONS"):  # CORS preflights never carry the key
            await self.app(scope, receive, send)
            return
        client = scope.get("client")
        client_ip = client[0] if client else "unknown"
        if self.failures.blocked(client_ip):
            await _drain(receive)
            await _json(send, 429, b'{"detail":"Too many failed authentication attempts"}',
                        [(b"retry-after", b"60")])
            return
        presented = None
        for name, value in scope.get("headers", []):
            if name == self.header:
                presented = value.decode("latin-1")
                break
        if not self.is_well_formed(presented):
            self.failures.hit(client_ip)
            await _drain(receive)
            await _json(send, 401, b'{"detail":"Invalid or missing API key"}',
                        [(b"www-authenticate", b"ApiKey")])
            return
        await self.app(scope, receive, send)


async def _drain(receive: Receive) -> None:
    """Read and discard the request body (bounded by BodySizeLimitMiddleware's receive wrapper)."""
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            return
        if message["type"] == "http.request" and not message.get("more_body", False):
            return


class SecurityHeadersMiddleware:
    """Add defensive headers and a server-generated request id to every response."""

    def __init__(self, app: ASGIApp, enable_hsts: bool = False,
                 csp_overrides: dict[str, bytes] | None = None) -> None:
        self.app = app
        # Exact path -> CSP. Used only for the development-mode API docs page.
        self.csp_overrides = csp_overrides or {}
        self.headers = [
            (b"x-content-type-options", b"nosniff"),
            (b"x-frame-options", b"DENY"),
            (b"referrer-policy", b"no-referrer"),
            (b"content-security-policy", b"default-src 'none'; frame-ancestors 'none'; base-uri 'none'"),
            (b"cross-origin-resource-policy", b"same-origin"),
            (b"cross-origin-opener-policy", b"same-origin"),
            (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
            (b"cache-control", b"no-store"),
        ]
        if enable_hsts:
            self.headers.append((b"strict-transport-security", b"max-age=63072000; includeSubDomains"))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        # Never trust a client-supplied request id.
        request_id = uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        csp_override = self.csp_overrides.get(scope.get("path", ""))

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                existing = [(k, v) for k, v in message.get("headers", []) if k.lower() != b"server"]
                names = {k.lower() for k, _ in existing}
                extra = [
                    (k, csp_override if (csp_override and k == b"content-security-policy") else v)
                    for k, v in self.headers if k not in names
                ]
                message["headers"] = existing + extra + [(b"x-request-id", request_id.encode())]
            await send(message)

        await self.app(scope, receive, send_with_headers)


async def _json(send: Send, status: int, body: bytes, extra_headers: list[tuple[bytes, bytes]]) -> None:
    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
            *extra_headers,
        ],
    })
    await send({"type": "http.response.body", "body": body})


async def _plain(send: Send, status: int, body: bytes) -> None:
    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [
            (b"content-type", b"text/plain; charset=utf-8"),
            (b"content-length", str(len(body)).encode()),
            (b"connection", b"close"),
        ],
    })
    await send({"type": "http.response.body", "body": body})
