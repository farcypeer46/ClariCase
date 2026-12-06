"""Single-instance demo serving the built UI and API.

Use the factory behind the supplied HTTPS reverse proxy. The development API
keeps its loopback restriction; production services keep their own boundaries.
"""
from __future__ import annotations

import base64
import binascii
from contextlib import asynccontextmanager
from dataclasses import dataclass
import hashlib
import hmac
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from src.app import web_api
from src.app.inference import local_model
from src.app.security import RateLimiter
from src.app.settings import data_directory
from src.app.taxonomy import issue_catalog, team_catalog

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DemoConfig:
    origin: str
    username: str
    password_sha256: str
    static_dir: Path
    require_login: bool = True

    @classmethod
    def from_env(cls):
        if os.getenv("CLARICASE_ENV") != "demo":
            raise RuntimeError("The hosted demo requires CLARICASE_ENV=demo")
        if os.getenv("WEB_CONCURRENCY", "1") != "1":
            raise RuntimeError("The demo uses one worker and one persistent data volume")
        origin = os.getenv("CLARICASE_PUBLIC_ORIGIN", "").rstrip("/")
        parsed = urlsplit(origin)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.path
                or parsed.query or parsed.fragment or parsed.username or parsed.password):
            raise RuntimeError("Set CLARICASE_PUBLIC_ORIGIN to the HTTPS demo origin")
        username = os.getenv("CLARICASE_DEMO_USER", "presenter")
        digest = os.getenv("CLARICASE_DEMO_PASSWORD_SHA256", "")
        require_login = os.getenv("CLARICASE_DEMO_PUBLIC", "false").lower() != "true"
        if require_login and (not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", username)
                              or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise RuntimeError("Generate the demo login with scripts/package_azure_demo.py")
        static_dir = Path(os.getenv("CLARICASE_STATIC_DIR", str(ROOT / "web/dist")))
        if not (static_dir / "index.html").is_file():
            raise RuntimeError("Build the frontend before starting the hosted demo")
        if not os.getenv("CLARICASE_DATA_DIR"):
            raise RuntimeError("Set CLARICASE_DATA_DIR to the persistent demo volume")
        return cls(origin, username, digest, static_dir, require_login)


class DemoBoundary:
    """Enforce TLS, origin and limits, with optional shared demo authentication."""
    def __init__(self, app, config: DemoConfig):
        self.app, self.config = app, config
        self.requests = RateLimiter(600, 60)
        self.logins = RateLimiter(20, 300)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        path = scope.get("path", "")
        if path == "/healthz" and scope["method"] in ("GET", "HEAD"):
            return await self.app(scope, receive, send)

        async def reject(message, status, extra=None):
            return await JSONResponse({"detail": message}, status_code=status,
                                      headers={"Cache-Control": "no-store", **(extra or {})})(scope, receive, send)

        expected_host = urlsplit(self.config.origin).netloc.lower()
        if scope.get("scheme") != "https" or headers.get(b"host", b"").decode().lower() != expected_host:
            return await reject("Use the configured HTTPS demo address.", 403)
        origin = headers.get(b"origin", b"").decode()
        # A presenter may follow the home-page link from email or a slide.
        # Only a top-level, read-only document navigation gets this exception.
        landing_navigation = (path in ("/", "/index.html")
                              and scope["method"] in ("GET", "HEAD")
                              and headers.get(b"sec-fetch-mode") == b"navigate"
                              and headers.get(b"sec-fetch-dest") == b"document")
        if ((origin and origin != self.config.origin)
                or (headers.get(b"sec-fetch-site") == b"cross-site" and not landing_navigation)):
            return await reject("Cross-site workspace access is not allowed.", 403)
        client = (scope.get("client") or ("unknown",))[0]
        if not self.requests.allow(client):
            return await reject("Too many requests; retry shortly.", 429, {"Retry-After": "60"})
        if self.config.require_login:
            authorization = headers.get(b"authorization", b"")
            valid = False
            if len(authorization) <= 4096:
                try:
                    kind, encoded = authorization.split(b" ", 1)
                    username, password = base64.b64decode(encoded, validate=True).decode("utf-8").split(":", 1)
                    valid = (kind.lower() == b"basic"
                             and hmac.compare_digest(username.encode(), self.config.username.encode())
                             and hmac.compare_digest(hashlib.sha256(password.encode()).hexdigest(), self.config.password_sha256))
                except (ValueError, UnicodeError, binascii.Error):
                    pass
            if not valid:
                if not self.logins.allow(client):
                    return await reject("Too many login attempts; retry in five minutes.", 429, {"Retry-After": "300"})
                return await reject("Sign in to the demo workspace.", 401,
                                    {"WWW-Authenticate": 'Basic realm="ClariCase demo", charset="UTF-8"'})
        scope["demo_user"] = self.config.username if self.config.require_login else "public demo visitor"

        body = bytearray()
        while True:
            part = await receive()
            if part["type"] == "http.disconnect":
                return
            body.extend(part.get("body", b""))
            if len(body) > web_api.MAX_BODY:
                return await reject("Upload exceeds the 10 MB file limit.", 413)
            if not part.get("more_body", False):
                break
        delivered = False

        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        async def secure_send(message):
            if message["type"] == "http.response.start":
                values = list(message.get("headers", []))
                values += [(b"x-content-type-options", b"nosniff"),
                           (b"x-frame-options", b"DENY"),
                           (b"referrer-policy", b"same-origin")]
                if path.startswith("/api/") or path in ("/", "/index.html"):
                    values.append((b"cache-control", b"no-store"))
                elif path.startswith("/assets/"):
                    values.append((b"cache-control", b"private, max-age=31536000, immutable"))
                else:
                    values.append((b"cache-control", b"private, max-age=3600"))
                message = {**message, "headers": values}
            await send(message)

        await self.app(scope, replay, secure_send)


def create_app(config: DemoConfig | None = None):
    config = config or DemoConfig.from_env()

    @asynccontextmanager
    async def lifespan(app):
        directory = data_directory()
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        issue_catalog()
        team_catalog()
        web_api.get_store()
        web_api.get_runner()
        if not os.getenv("CLARICASE_PRODUCT_URL"):
            local_model()  # Fail before readiness if an artifact or dependency is missing.
        app.state.ready = True
        yield
        app.state.ready = False
        web_api.get_runner().pool.shutdown(wait=True)
        web_api.get_runner.cache_clear()
        web_api.get_store.cache_clear()

    app = FastAPI(title="ClariCase demo", docs_url=None, redoc_url=None,
                  openapi_url=None, lifespan=lifespan)
    app.state.ready = False
    app.add_middleware(DemoBoundary, config=config)
    app.add_exception_handler(Exception, web_api.safe_failure)

    @app.get("/healthz", include_in_schema=False)
    def ready():
        return JSONResponse({"status": "ok" if app.state.ready else "starting"},
                            status_code=200 if app.state.ready else 503)

    app.include_router(web_api.router)
    # Mount after API routes. Missing API paths stay 404, never index.html/200.
    app.mount("/", StaticFiles(directory=config.static_dir, html=True), name="studio")
    return app
