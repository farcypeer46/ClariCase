"""Small ASGI boundary for externally reachable APIs; no complaint bodies logged."""
import hmac
import os
import time
from collections import OrderedDict

from starlette.responses import JSONResponse


class RequestBoundary:
    def __init__(self, app, *, max_bytes=128000, requests_per_minute=600):
        self.app = app
        self.max_bytes, self.limit = max_bytes, requests_per_minute
        self.token = os.getenv("CLARICASE_SERVICE_TOKEN", "")
        if os.getenv("CLARICASE_ENV") == "production" and not self.token:
            raise RuntimeError("Production API requires CLARICASE_SERVICE_TOKEN")
        self.windows = OrderedDict()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] == "/healthz":
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        if self.token and not hmac.compare_digest(
            headers.get(b"authorization", b""), ("Bearer " + self.token).encode()
        ):
            return await JSONResponse({"detail": "unauthorized"}, 401)(scope, receive, send)
        now = time.monotonic()
        while self.windows and next(iter(self.windows.values()))[0] <= now - 60:
            self.windows.popitem(last=False)
        key = (scope.get("client") or ("unknown",))[0]
        start, count = self.windows.get(key, (now, 0))
        if count >= self.limit or (key not in self.windows and len(self.windows) >= 10000):
            return await JSONResponse({"detail": "rate_limited"}, 429, headers={"Retry-After": "60"})(scope, receive, send)
        self.windows[key] = (start, count + 1)
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body.extend(message.get("body", b""))
            if len(body) > self.max_bytes:
                return await JSONResponse({"detail": "request_too_large"}, 413)(scope, receive, send)
            if not message.get("more_body", False):
                break
        delivered = False

        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)
