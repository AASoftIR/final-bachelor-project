"""Local-only application request policy.

The UI runs on loopback and does not use accounts. Reject cross-site browser
writes and host-header rebinding instead of exposing document mutations.
"""
from __future__ import annotations

from urllib.parse import urlsplit

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_MUTATIONS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def is_loopback_host(host: str) -> bool:
    try:
        parsed = urlsplit("http://" + host)
        return (parsed.hostname in LOOPBACK_HOSTS and parsed.port is not None
                and not parsed.username and not parsed.password
                and not parsed.path and not parsed.query and not parsed.fragment)
    except ValueError:
        return False


def is_allowed_origin(origin: str) -> bool:
    try:
        parsed = urlsplit(origin)
        return (parsed.scheme == "http" and parsed.hostname in LOOPBACK_HOSTS
                and parsed.port == 8788 and not parsed.username and not parsed.password
                and not parsed.path.strip("/") and not parsed.query and not parsed.fragment)
    except ValueError:
        return False


class LoopbackGuard(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        if not is_loopback_host(request.headers.get("host", "")):
            return JSONResponse({"detail": "Invalid local host"}, status_code=400)
        if request.method in _MUTATIONS:
            origin = request.headers.get("origin")
            if origin is not None and not is_allowed_origin(origin):
                return JSONResponse({"detail": "Cross-site write blocked"}, status_code=403)
            if request.headers.get("sec-fetch-site", "").lower() == "cross-site":
                return JSONResponse({"detail": "Cross-site write blocked"}, status_code=403)
        return await call_next(request)
