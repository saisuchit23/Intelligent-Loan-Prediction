"""
src/security.py

Origin/CORS validation and supplementary response-hardening helpers that
complement Flask-WTF (CSRF), Flask-Talisman (security headers & CSP), and
Flask-Limiter (Redis/in-memory rate limiting).
"""

from __future__ import annotations

import hmac
from typing import Optional, Tuple
from urllib.parse import urlparse

from flask import Request, Response, request

from src import config


def _normalize_origin(origin: str) -> str:
    parsed = urlparse(origin.strip())
    if not parsed.scheme or not parsed.netloc:
        return ""
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"


def is_origin_allowed(origin: Optional[str], req: Optional[Request] = None) -> Tuple[bool, bool]:
    """
    Validate an HTTP Origin header.
    Returns (allowed, is_explicit_cors_origin).
    - Empty/absent Origin -> allowed.
    - Matches request host/scheme -> allowed (same-origin).
    - In config.CORS_ALLOWED_ORIGINS -> allowed (explicit CORS allowlist).
    - Anything else -> denied.
    """
    if not origin:
        return True, False

    norm_origin = _normalize_origin(origin)
    if not norm_origin:
        return False, False

    req = req or request
    host_url = _normalize_origin(req.host_url)
    if host_url and hmac.compare_digest(norm_origin, host_url):
        return True, False

    allowed_list = {_normalize_origin(o) for o in config.CORS_ALLOWED_ORIGINS}
    if norm_origin in allowed_list:
        return True, True

    return False, False


def apply_supplementary_headers(response: Response, req: Optional[Request] = None) -> Response:
    """Apply COOP, CORP, strict CORS allowlist, and cache headers."""
    req = req or request

    response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
    response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")

    origin = req.headers.get("Origin")
    allowed, is_cors = is_origin_allowed(origin, req)
    if origin and allowed and is_cors:
        response.headers["Access-Control-Allow-Origin"] = _normalize_origin(origin)
        response.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, X-CSRFToken, X-CSRF-Token"
        response.headers["Access-Control-Allow-Credentials"] = "true"
        response.headers.setdefault("Vary", "Origin")
    elif origin:
        response.headers.setdefault("Vary", "Origin")

    if req.path.startswith("/static/"):
        if config.FLASK_DEBUG:
            response.headers["Cache-Control"] = "no-cache"
        else:
            response.headers.setdefault("Cache-Control", "public, max-age=3600")
    else:
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"

    return response
