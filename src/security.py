"""
src/security.py

Application security controls for the LoanSense AI Flask app:
- Per-request CSP nonces and strict HTTP security headers
- Strict CORS / Origin validation (same-origin by default, no wildcards)
- Session-bound CSRF token generation and constant-time validation
- Thread-safe, memory-bounded sliding-window rate limiting
"""

from __future__ import annotations

import hmac
import math
import secrets
import threading
import time
from collections import deque
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse

from flask import Request, Response, g, request, session

from src import config

_CSRF_SESSION_KEY = "_csrf_token"
_MAX_TRACKED_KEYS = 10_000


class SlidingWindowRateLimiter:
    """Thread-safe, memory-bounded in-memory sliding-window rate limiter."""

    def __init__(self, max_keys: int = _MAX_TRACKED_KEYS) -> None:
        self._lock = threading.Lock()
        self._buckets: Dict[str, deque[float]] = {}
        self._max_keys = max_keys

    def reset(self) -> None:
        """Clear all recorded rate-limit buckets (useful in tests)."""
        with self._lock:
            self._buckets.clear()

    def check(self, key: str, limit: int, window_seconds: int = 60) -> Tuple[bool, int, int]:
        """
        Record an attempt for *key* and return (allowed, remaining, retry_after_seconds).
        """
        now = time.monotonic()
        cutoff = now - window_seconds

        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                if len(self._buckets) >= self._max_keys:
                    self._evict_stale(cutoff)
                bucket = deque()
                self._buckets[key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= limit:
                oldest = bucket[0]
                retry_after = max(1, int(math.ceil((oldest + window_seconds) - now)))
                return False, 0, retry_after

            bucket.append(now)
            remaining = max(0, limit - len(bucket))
            return True, remaining, 0

    def _evict_stale(self, cutoff: float) -> None:
        stale_keys = [
            k for k, dq in self._buckets.items()
            if not dq or dq[-1] <= cutoff
        ]
        for k in stale_keys:
            del self._buckets[k]
        # If still at capacity (e.g. active flood from many keys), drop oldest buckets
        while len(self._buckets) >= self._max_keys:
            oldest_key = next(iter(self._buckets))
            del self._buckets[oldest_key]


rate_limiter = SlidingWindowRateLimiter()


def get_client_ip(req: Optional[Request] = None) -> str:
    """
    Determine client IP safely. Only inspects X-Forwarded-For when
    TRUST_PROXY_COUNT > 0 is explicitly configured; otherwise uses remote_addr
    so clients cannot spoof X-Forwarded-For to bypass rate limits.
    """
    req = req or request
    if config.TRUST_PROXY_COUNT > 0:
        xff = req.headers.get("X-Forwarded-For", "")
        if xff:
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            if parts:
                idx = max(0, len(parts) - config.TRUST_PROXY_COUNT)
                return parts[idx]
    return req.remote_addr or "unknown"


def get_csp_nonce() -> str:
    """Return the per-request cryptographic CSP nonce."""
    nonce = getattr(g, "csp_nonce", None)
    if not nonce:
        nonce = secrets.token_urlsafe(16)
        g.csp_nonce = nonce
    return nonce


def get_csrf_token() -> str:
    """Return the session-bound CSRF token, creating one if absent."""
    token = session.get(_CSRF_SESSION_KEY)
    if not isinstance(token, str) or len(token) < 32:
        token = secrets.token_urlsafe(32)
        session[_CSRF_SESSION_KEY] = token
    return token


def validate_csrf_token(submitted_token: Optional[str]) -> bool:
    """Constant-time verification of a submitted CSRF token against session."""
    expected = session.get(_CSRF_SESSION_KEY)
    if not isinstance(expected, str) or not expected:
        return False
    if not isinstance(submitted_token, str) or not submitted_token:
        return False
    return hmac.compare_digest(expected, submitted_token)


def extract_csrf_token(req: Optional[Request] = None) -> Optional[str]:
    """Extract CSRF token from headers, form data, or JSON body."""
    req = req or request
    header_token = req.headers.get("X-CSRF-Token")
    if header_token:
        return header_token.strip()
    form_token = req.form.get("csrf_token")
    if form_token:
        return form_token.strip()
    if req.is_json:
        payload = req.get_json(silent=True)
        if isinstance(payload, dict):
            json_token = payload.get("csrf_token")
            if isinstance(json_token, str):
                return json_token.strip()
    return None


def _normalize_origin(origin: str) -> str:
    parsed = urlparse(origin.strip())
    if not parsed.scheme or not parsed.netloc:
        return ""
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"


def is_origin_allowed(origin: Optional[str], req: Optional[Request] = None) -> Tuple[bool, bool]:
    """
    Validate an HTTP Origin header.
    Returns (allowed, is_explicit_cors_origin).
    - Empty/absent Origin -> allowed (same-origin non-browser or GET navigation).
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


def apply_security_headers(response: Response, req: Optional[Request] = None) -> Response:
    """Attach strict HTTP security headers and CSP to the Flask response."""
    req = req or request
    nonce = get_csp_nonce()

    # Strict nonce-based script-src (no 'unsafe-inline', no 'unsafe-eval').
    csp = (
        "default-src 'self'; "
        f"script-src 'self' 'nonce-{nonce}'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://cdnjs.cloudflare.com; "
        "font-src 'self' https://fonts.gstatic.com https://cdnjs.cloudflare.com; "
        "img-src 'self' data:; "
        "connect-src 'self'; "
        "frame-ancestors 'none'; "
        "base-uri 'self'; "
        "form-action 'self'; "
        "object-src 'none'"
    )
    response.headers["Content-Security-Policy"] = csp
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = (
        "geolocation=(), microphone=(), camera=(), payment=(), usb=()"
    )
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"

    if req.is_secure or config.ENABLE_HSTS:
        response.headers["Strict-Transport-Security"] = (
            "max-age=31536000; includeSubDomains"
        )

    # Apply strict CORS headers ONLY when the Origin is explicitly allowlisted
    origin = req.headers.get("Origin")
    allowed, is_cors = is_origin_allowed(origin, req)
    if origin and allowed and is_cors:
        response.headers["Access-Control-Allow-Origin"] = _normalize_origin(origin)
        response.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, X-CSRF-Token"
        response.headers["Access-Control-Allow-Credentials"] = "true"
        response.headers.setdefault("Vary", "Origin")
    elif origin:
        response.headers.setdefault("Vary", "Origin")

    # Prevent caching of dynamic HTML and JSON responses; allow short caching for static assets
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

