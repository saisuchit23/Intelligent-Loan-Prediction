"""
test_security.py

Comprehensive security verification suite for LoanSense AI:
- Debug mode disabled by default
- No hardcoded fallback SECRET_KEY
- Security headers & strict nonce-based CSP (no unsafe-inline scripts)
- Cookie flags (HttpOnly, SameSite=Lax)
- CSRF enforcement on POST /predict and POST /api/simulate
- Strict CORS / Origin validation (rejects unauthorized origins, no wildcard)
- XSS escaping on reflected invalid form inputs
- Numeric edge cases (NaN, Inf, overflow) and malformed JSON type confusion
- Payload size limit (413)
- Sliding-window rate limiting (429 + Retry-After)
"""

import os
import re
import sys
import tempfile

os.environ["LOKY_MAX_CPU_COUNT"] = "1"
os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()
sys.path.insert(0, ".")

from app import app
from src import config
from src.predict import DEMO_SCENARIOS, validate_and_coerce_input
from src.security import rate_limiter


def _get_csrf(client) -> str:
    res = client.get("/")
    assert res.status_code == 200
    match = re.search(r'<meta name="csrf-token" content="([^"]+)">', res.data.decode("utf-8"))
    assert match is not None
    return match.group(1)


def test_config_and_debug_defaults():
    print("[1/8] Checking debug mode and secret key configuration...")
    assert config.FLASK_DEBUG is False, "FLASK_DEBUG must default to False"
    assert app.debug is False, "Flask app.debug must be False"
    assert config.SECRET_KEY != "dev-only-insecure-key-change-me"
    assert len(config.SECRET_KEY) >= 32
    assert app.config["SESSION_COOKIE_HTTPONLY"] is True
    assert app.config["SESSION_COOKIE_SAMESITE"] == "Lax"
    print("  ✓ Debug mode is OFF, SECRET_KEY is strong, and session cookie flags are set.")


def test_security_headers_and_csp():
    print("[2/8] Checking HTTP security headers and strict nonce-based CSP...")
    rate_limiter.reset()
    client = app.test_client()
    res = client.get("/")
    assert res.status_code == 200

    assert res.headers.get("X-Content-Type-Options") == "nosniff"
    assert res.headers.get("X-Frame-Options") == "DENY"
    assert res.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert "geolocation=()" in (res.headers.get("Permissions-Policy") or "")
    assert res.headers.get("Cross-Origin-Opener-Policy") == "same-origin"
    assert res.headers.get("Cross-Origin-Resource-Policy") == "same-origin"

    csp = res.headers.get("Content-Security-Policy", "")
    assert "default-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp
    assert "object-src 'none'" in csp
    assert "script-src 'self' 'nonce-" in csp
    script_src = [part for part in csp.split(";") if "script-src" in part][0]
    assert "'unsafe-inline'" not in script_src
    assert "'unsafe-eval'" not in script_src

    html = res.data.decode("utf-8")
    nonce_match = re.search(r"'nonce-([^']+)'", script_src)
    assert nonce_match is not None
    assert f'nonce="{nonce_match.group(1)}"' in html
    assert "onclick=" not in html.lower()
    print("  ✓ All security headers and strict CSP nonce verified.")


def test_csrf_protection():
    print("[3/8] Testing CSRF protection on POST /predict and POST /api/simulate...")
    rate_limiter.reset()
    client = app.test_client()
    valid = DEMO_SCENARIOS["demo_strong_1"]["values"]

    # Missing CSRF token -> 403
    r1 = client.post("/predict", data=valid)
    assert r1.status_code == 403, f"Expected 403 without CSRF, got {r1.status_code}"

    r2 = client.post("/api/simulate", json=valid)
    assert r2.status_code == 403, f"Expected 403 without CSRF, got {r2.status_code}"

    # Wrong CSRF token -> 403
    csrf = _get_csrf(client)
    r3 = client.post("/api/simulate", json=valid, headers={"X-CSRF-Token": csrf + "tampered"})
    assert r3.status_code == 403

    # Valid CSRF token -> 200
    r4 = client.post("/api/simulate", json=valid, headers={"X-CSRF-Token": csrf})
    assert r4.status_code == 200
    print("  ✓ Missing and tampered CSRF tokens rejected with 403; valid token accepted.")


def test_cors_and_origin_enforcement():
    print("[4/8] Testing strict CORS and Origin validation...")
    rate_limiter.reset()
    client = app.test_client()
    csrf = _get_csrf(client)
    valid = DEMO_SCENARIOS["demo_strong_1"]["values"]

    # Wildcard CORS must never be present
    res_get = client.get("/", headers={"Origin": "https://evil.example.com"})
    assert res_get.status_code == 403
    assert "Access-Control-Allow-Origin" not in res_get.headers

    # Unauthorized cross-origin POST to /api/simulate must be blocked
    res_post = client.post(
        "/api/simulate",
        json=valid,
        headers={"Origin": "https://evil.example.com", "X-CSRF-Token": csrf},
    )
    assert res_post.status_code == 403
    assert res_post.headers.get("Access-Control-Allow-Origin") != "*"

    # Unauthorized OPTIONS preflight must be blocked
    res_opt = client.options("/api/simulate", headers={"Origin": "https://evil.example.com"})
    assert res_opt.status_code == 403
    print("  ✓ Unauthorized cross-origin requests and preflights blocked (no wildcard CORS).")


def test_xss_escaping_and_error_sanitization():
    print("[5/8] Testing XSS escaping and safe error handling...")
    rate_limiter.reset()
    client = app.test_client()
    csrf = _get_csrf(client)

    xss_payload = '<script>alert("xss")</script>'
    res = client.post(
        "/predict",
        data={"ApplicantIncome": xss_payload, "csrf_token": csrf},
    )
    assert res.status_code == 400
    body = res.data.decode("utf-8")
    assert xss_payload not in body, "Raw unescaped script payload must not appear in HTML"
    assert "&lt;script&gt;" in body or "&#34;" in body

    # Malformed non-object JSON payload to /api/simulate must return 400, not 500
    res_list = client.post(
        "/api/simulate",
        data="[1, 2, 3]",
        content_type="application/json",
        headers={"X-CSRF-Token": csrf},
    )
    assert res_list.status_code == 400
    assert res_list.get_json()["success"] is False
    print("  ✓ XSS payloads escaped and malformed JSON payloads handled safely without 500.")


def test_numeric_and_type_validation_hardening():
    print("[6/8] Testing NaN, Infinity, overflow, and type-confusion rejection...")
    base = dict(DEMO_SCENARIOS["demo_strong_1"]["values"])

    for bad_num in ("nan", "NaN", "inf", "-inf", "Infinity", "1e20", "-1"):
        bad = dict(base)
        bad["ApplicantIncome"] = bad_num
        try:
            validate_and_coerce_input(bad)
            assert False, f"Expected ValueError for ApplicantIncome={bad_num!r}"
        except ValueError:
            pass

    # Non-integer Num_Existing_Loans
    bad_loans = dict(DEMO_SCENARIOS["demo_strong_2"]["values"])
    bad_loans["Num_Existing_Loans"] = "1.5"
    try:
        validate_and_coerce_input(bad_loans)
        assert False, "Expected ValueError for fractional Num_Existing_Loans"
    except ValueError:
        pass

    # Control characters / type confusion
    bad_ctrl = dict(base)
    bad_ctrl["Gender"] = "Male\x00"
    try:
        validate_and_coerce_input(bad_ctrl)
        assert False, "Expected ValueError for null-byte control char"
    except ValueError:
        pass

    # Non-mapping payload
    try:
        validate_and_coerce_input(["not", "a", "dict"])  # type: ignore[arg-type]
        assert False, "Expected ValueError for list input"
    except ValueError:
        pass

    print("  ✓ NaN, Infinity, oversized numbers, fractional counts, and control chars rejected.")


def test_payload_size_limit():
    print("[7/8] Testing MAX_CONTENT_LENGTH payload limit (413)...")
    rate_limiter.reset()
    client = app.test_client()
    csrf = _get_csrf(client)
    oversized = "x" * (config.MAX_CONTENT_LENGTH + 1024)
    res = client.post(
        "/api/simulate",
        data=oversized,
        content_type="application/json",
        headers={"X-CSRF-Token": csrf},
    )
    assert res.status_code == 413, f"Expected 413 for oversized body, got {res.status_code}"
    print("  ✓ Oversized request payloads rejected with HTTP 413.")


def test_rate_limiting():
    print("[8/8] Testing sliding-window rate limiter (429 + Retry-After)...")
    rate_limiter.reset()
    client = app.test_client()
    csrf = _get_csrf(client)
    valid = DEMO_SCENARIOS["demo_strong_1"]["values"]

    hit_429 = False
    for _ in range(config.RATE_LIMIT_API_PER_MIN + 5):
        res = client.post("/api/simulate", json=valid, headers={"X-CSRF-Token": csrf})
        if res.status_code == 429:
            assert "Retry-After" in res.headers
            assert res.get_json()["success"] is False
            hit_429 = True
            break
        assert res.status_code == 200

    assert hit_429, "Expected rate limiter to trigger 429 Too Many Requests"
    rate_limiter.reset()
    print("  ✓ Rate limiter enforced 429 Too Many Requests with Retry-After header.")


def test_additional_routes_and_templates():
    print("[9/9] Testing rejection page, loan-documents, and 404 routes...")
    rate_limiter.reset()
    client = app.test_client()
    csrf = _get_csrf(client)

    weak_data = dict(DEMO_SCENARIOS["demo_weak_1"]["values"])
    weak_data["csrf_token"] = csrf
    res_rej = client.post("/predict", data=weak_data)
    assert res_rej.status_code == 200
    html_rej = res_rej.data.decode("utf-8")
    assert "Rejection Analysis" in html_rej
    assert "onclick=" not in html_rej.lower()

    res_docs = client.get("/loan-documents?type=Home+Loan")
    assert res_docs.status_code == 200
    html_docs = res_docs.data.decode("utf-8")
    assert "onclick=" not in html_docs.lower()

    res_404 = client.get("/nonexistent-route")
    assert res_404.status_code == 404
    print("  ✓ Rejection analysis, loan-documents, and 404 routes passed with no inline handlers.")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("RUNNING SECURITY AUDIT TEST SUITE")
    print("=" * 70)
    test_config_and_debug_defaults()
    test_security_headers_and_csp()
    test_csrf_protection()
    test_cors_and_origin_enforcement()
    test_xss_escaping_and_error_sanitization()
    test_numeric_and_type_validation_hardening()
    test_payload_size_limit()
    test_rate_limiting()
    test_additional_routes_and_templates()
    print("=" * 70)
    print("ALL SECURITY TESTS PASSED (9/9 SUITES SUCCESSFUL)!")
    print("=" * 70 + "\n")
