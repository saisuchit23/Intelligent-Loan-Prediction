"""
test_security.py

Comprehensive pytest & CLI security test suite for LoanSense AI:
- Debug mode disabled by default & SECRET_KEY required in production
- Flask-Talisman headers & strict CSP (allows only 'self' and Bootstrap CDN)
- Secure session cookie flags (HttpOnly, SameSite=Lax, Secure)
- Flask-WTF CSRF enforcement (rejects missing/tampered tokens)
- Flask-Limiter rate limiting on /predict (20/min per IP -> 429)
- Invalid input & upper-bound numeric validation + XSS escaping
- SHA-256 verification of models/best_model_pipeline.joblib (refuses mismatch)
- Displayed confidence rounded to nearest 5%
- No applicant inputs logged during prediction
- /healthz readiness endpoint, MAX_CONTENT_LENGTH (413), and generic 500 handler
"""

import importlib
import logging
import os
import re
import sys
import tempfile
from pathlib import Path

os.environ["LOKY_MAX_CPU_COUNT"] = "1"
os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()
sys.path.insert(0, ".")

from app import app, limiter
from src import config
from src.predict import (
    DEMO_SCENARIOS,
    ModelIntegrityError,
    _load_pipeline,
    round_confidence_to_5,
    validate_and_coerce_input,
    verify_model_integrity,
)


def _reset_rate_limiter() -> None:
    limiter.reset()


def _get_csrf(client) -> str:
    res = client.get("/")
    assert res.status_code == 200
    match = re.search(r'<meta name="csrf-token" content="([^"]+)">', res.data.decode("utf-8"))
    assert match is not None
    return match.group(1)


def test_config_and_secret_key_required_in_production():
    print("[1/11] Checking debug defaults, cookie flags, and production SECRET_KEY enforcement...")
    assert config.FLASK_DEBUG is False
    assert app.debug is False
    assert app.config["SESSION_COOKIE_HTTPONLY"] is True
    assert app.config["SESSION_COOKIE_SAMESITE"] == "Lax"
    assert app.config["SESSION_COOKIE_SECURE"] is True

    # Simulate production without SECRET_KEY -> must raise RuntimeError
    orig_app_env = os.environ.get("APP_ENV")
    orig_secret = os.environ.get("SECRET_KEY")
    try:
        os.environ["APP_ENV"] = "production"
        os.environ.pop("SECRET_KEY", None)
        try:
            importlib.reload(config)
            assert False, "Expected RuntimeError when APP_ENV=production without SECRET_KEY"
        except RuntimeError as exc:
            assert "SECRET_KEY" in str(exc)
    finally:
        if orig_app_env is None:
            os.environ.pop("APP_ENV", None)
        else:
            os.environ["APP_ENV"] = orig_app_env
        if orig_secret is None:
            os.environ.pop("SECRET_KEY", None)
        else:
            os.environ["SECRET_KEY"] = orig_secret
        importlib.reload(config)
    print("  ✓ Production SECRET_KEY requirement and secure cookie flags verified.")


def test_talisman_headers_and_bootstrap_only_csp():
    print("[2/11] Checking Flask-Talisman headers and strict self + Bootstrap CDN CSP...")
    _reset_rate_limiter()
    client = app.test_client()
    res = client.get("/")
    assert res.status_code == 200

    assert res.headers.get("X-Content-Type-Options") == "nosniff"
    assert res.headers.get("X-Frame-Options") == "DENY"
    assert res.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert res.headers.get("Cross-Origin-Opener-Policy") == "same-origin"
    assert res.headers.get("Cross-Origin-Resource-Policy") == "same-origin"

    csp = res.headers.get("Content-Security-Policy", "")
    assert "default-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp
    assert "object-src 'none'" in csp
    assert "https://cdn.jsdelivr.net" in csp
    assert "fonts.googleapis.com" not in csp
    assert "cdnjs.cloudflare.com" not in csp

    script_src = [part for part in csp.split(";") if "script-src" in part][0]
    assert "'unsafe-inline'" not in script_src
    assert "'unsafe-eval'" not in script_src
    nonce_match = re.search(r"'nonce-([^']+)'", script_src)
    assert nonce_match is not None

    html = res.data.decode("utf-8")
    assert f'nonce="{nonce_match.group(1)}"' in html
    assert "onclick=" not in html.lower()
    print("  ✓ Flask-Talisman headers and self + Bootstrap CDN CSP verified.")


def test_csrf_rejection():
    print("[3/11] Testing Flask-WTF CSRF rejection on /predict and /api/simulate...")
    _reset_rate_limiter()
    client = app.test_client()
    valid = DEMO_SCENARIOS["demo_strong_1"]["values"]

    # Missing CSRF token -> 403
    r1 = client.post("/predict", data=valid)
    assert r1.status_code == 403

    r2 = client.post("/api/simulate", json=valid)
    assert r2.status_code == 403

    # Tampered CSRF token -> 403
    csrf = _get_csrf(client)
    r3 = client.post("/predict", data={**valid, "csrf_token": csrf + "tampered"})
    assert r3.status_code == 403

    r4 = client.post("/api/simulate", json=valid, headers={"X-CSRFToken": csrf + "tampered"})
    assert r4.status_code == 403

    # Valid CSRF token -> 200
    r5 = client.post("/api/simulate", json=valid, headers={"X-CSRFToken": csrf})
    assert r5.status_code == 200
    print("  ✓ Flask-WTF rejects missing/tampered CSRF tokens with 403.")


def test_rate_limiting_predict_20_per_min():
    print("[4/11] Testing Flask-Limiter 20/min per-IP rate limit on /predict...")
    _reset_rate_limiter()
    client = app.test_client()
    csrf = _get_csrf(client)
    valid = {**DEMO_SCENARIOS["demo_strong_1"]["values"], "csrf_token": csrf}

    for i in range(20):
        res = client.post("/predict", data=valid)
        assert res.status_code == 200, f"Request {i+1}/20 failed unexpectedly with {res.status_code}"

    # 21st request within the minute window must be blocked with 429
    blocked = client.post("/predict", data=valid)
    assert blocked.status_code == 429, f"Expected 429 on 21st /predict, got {blocked.status_code}"
    assert "Retry-After" in blocked.headers

    # /healthz must remain exempt from rate limiting
    health = client.get("/healthz")
    assert health.status_code == 200
    _reset_rate_limiter()
    print("  ✓ Flask-Limiter enforced 20/min on /predict (21st returned 429); /healthz exempt.")


def test_cors_and_origin_enforcement():
    print("[5/11] Testing strict Origin / CORS enforcement...")
    _reset_rate_limiter()
    client = app.test_client()
    csrf = _get_csrf(client)
    valid = DEMO_SCENARIOS["demo_strong_1"]["values"]

    res_get = client.get("/", headers={"Origin": "https://evil.example.com"})
    assert res_get.status_code == 403
    assert "Access-Control-Allow-Origin" not in res_get.headers

    res_post = client.post(
        "/api/simulate",
        json=valid,
        headers={"Origin": "https://evil.example.com", "X-CSRFToken": csrf},
    )
    assert res_post.status_code == 403
    print("  ✓ Unauthorized cross-origin requests blocked with 403.")


def test_invalid_input_upper_bounds_and_xss():
    print("[6/11] Testing invalid inputs, upper bounds, NaN/Inf, and XSS escaping...")
    base = dict(DEMO_SCENARIOS["demo_strong_1"]["values"])

    # Upper-bound enforcement on every numeric field
    upper_cases = [
        ("ApplicantIncome", str(config.MAX_APPLICANT_INCOME + 1)),
        ("CoapplicantIncome", str(config.MAX_COAPPLICANT_INCOME + 1)),
        ("LoanAmount", str(config.MAX_LOAN_AMOUNT + 1)),
        ("Loan_Amount_Term", str(config.MAX_LOAN_TERM_MONTHS + 1)),
        ("ApplicantIncome", "nan"),
        ("LoanAmount", "inf"),
        ("ApplicantIncome", "-10"),
    ]
    for field, bad_val in upper_cases:
        bad = dict(base)
        bad[field] = bad_val
        try:
            validate_and_coerce_input(bad)
            assert False, f"Expected ValueError for {field}={bad_val}"
        except ValueError:
            pass

    # Existing loan upper bounds
    bad_ex = dict(DEMO_SCENARIOS["demo_strong_2"]["values"])
    bad_ex["Num_Existing_Loans"] = str(config.MAX_EXISTING_LOANS + 1)
    try:
        validate_and_coerce_input(bad_ex)
        assert False, "Expected ValueError for Num_Existing_Loans above upper bound"
    except ValueError:
        pass

    bad_emi = dict(DEMO_SCENARIOS["demo_strong_2"]["values"])
    bad_emi["Existing_Monthly_EMI"] = str(config.MAX_EXISTING_MONTHLY_EMI + 1)
    try:
        validate_and_coerce_input(bad_emi)
        assert False, "Expected ValueError for Existing_Monthly_EMI above upper bound"
    except ValueError:
        pass

    # HTTP 400 + XSS escaping on /predict
    _reset_rate_limiter()
    client = app.test_client()
    csrf = _get_csrf(client)
    xss_payload = '<script>alert("xss")</script>'
    res = client.post("/predict", data={"ApplicantIncome": xss_payload, "csrf_token": csrf})
    assert res.status_code == 400
    body = res.data.decode("utf-8")
    assert xss_payload not in body
    print("  ✓ Upper bounds, NaN/Inf, invalid inputs, and XSS escaping verified.")


def test_sha256_model_integrity_verification():
    print("[7/11] Testing SHA-256 verification of best_model_pipeline.joblib...")
    assert config.BEST_MODEL_SHA256_PATH.exists()
    sha = verify_model_integrity()
    assert re.fullmatch(r"[0-9a-f]{64}", sha)

    # Tampered checksum must raise ModelIntegrityError before loading
    orig_sha_path = config.BEST_MODEL_SHA256_PATH
    with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8") as tmp:
        tmp.write("0" * 64 + "  best_model_pipeline.joblib\n")
        bad_sha_path = Path(tmp.name)

    try:
        config.BEST_MODEL_SHA256_PATH = bad_sha_path
        try:
            verify_model_integrity()
            assert False, "Expected ModelIntegrityError on SHA-256 mismatch"
        except ModelIntegrityError:
            pass
    finally:
        config.BEST_MODEL_SHA256_PATH = orig_sha_path
        bad_sha_path.unlink(missing_ok=True)

    assert _load_pipeline() is not None
    print("  ✓ SHA-256 verified at startup and refuses on checksum mismatch.")


def test_confidence_rounded_to_nearest_5():
    print("[8/11] Testing displayed confidence rounded to nearest 5%...")
    assert round_confidence_to_5(0.6650) == 65
    assert round_confidence_to_5(0.7674) == 75
    assert round_confidence_to_5(0.2324) == 25
    assert round_confidence_to_5(0.3924) == 40
    assert round_confidence_to_5(0.0) == 0
    assert round_confidence_to_5(1.0) == 100

    _reset_rate_limiter()
    client = app.test_client()
    csrf = _get_csrf(client)
    res_sim = client.post(
        "/api/simulate",
        json=DEMO_SCENARIOS["demo_strong_1"]["values"],
        headers={"X-CSRFToken": csrf},
    )
    assert res_sim.status_code == 200
    sim_json = res_sim.get_json()
    assert sim_json["displayed_confidence"] % 5 == 0

    res_pred = client.post("/predict", data={**DEMO_SCENARIOS["demo_strong_1"]["values"], "csrf_token": csrf})
    assert res_pred.status_code == 200
    html = res_pred.data.decode("utf-8")
    assert "Estimated probability of eligibility" in html
    assert f'data-value="{sim_json["displayed_confidence"]}"' in html
    assert f">{sim_json['displayed_confidence']}%<" in html
    print("  ✓ Displayed confidence is rounded to the nearest 5%.")


def test_no_applicant_inputs_logged(caplog):
    print("[9/11] Verifying applicant inputs are never logged...")
    _reset_rate_limiter()
    client = app.test_client()
    csrf = _get_csrf(client)

    sentinel_income = "7654321"
    sentinel_loan = "234567"
    payload = {
        **DEMO_SCENARIOS["demo_strong_1"]["values"],
        "ApplicantIncome": sentinel_income,
        "LoanAmount": sentinel_loan,
        "csrf_token": csrf,
    }
    with caplog.at_level(logging.DEBUG):
        res = client.post("/predict", data=payload)
        assert res.status_code == 200
    combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert sentinel_income not in combined_logs
    assert sentinel_loan not in combined_logs
    assert "Home Loan" not in combined_logs
    print("  ✓ Confirmed no applicant inputs appear in logs.")


def test_payload_size_limit_and_healthz():
    print("[10/11] Testing MAX_CONTENT_LENGTH (413) and /healthz...")
    _reset_rate_limiter()
    client = app.test_client()
    csrf = _get_csrf(client)

    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.get_json() == {"status": "ok", "model_ready": True}

    oversized = "x" * (config.MAX_CONTENT_LENGTH + 1024)
    res = client.post(
        "/api/simulate",
        data=oversized,
        content_type="application/json",
        headers={"X-CSRFToken": csrf},
    )
    assert res.status_code == 413
    print("  ✓ /healthz returned 200 OK and oversized payloads returned 413.")


def test_generic_500_handler():
    print("[11/11] Testing generic 500 handler does not leak stack traces...")
    _reset_rate_limiter()
    client = app.test_client()
    csrf = _get_csrf(client)

    import app as app_module
    orig_predict = app_module.predict_single

    def _boom(_applicant):
        raise ValueError("secret-internal-trace-detail")

    # /api/simulate catches unexpected non-ValueError; test unhandled Exception via AttributeError
    def _unhandled(_applicant):
        raise KeyError("secret-internal-column-key")

    try:
        app_module.predict_single = _unhandled
        res = client.post(
            "/api/simulate",
            json=DEMO_SCENARIOS["demo_strong_1"]["values"],
            headers={"X-CSRFToken": csrf},
        )
        assert res.status_code == 500
        body = res.data.decode("utf-8")
        assert "secret-internal-column-key" not in body
        assert "Traceback" not in body
        assert res.get_json()["error"] == "An internal server error occurred."
    finally:
        app_module.predict_single = orig_predict
    print("  ✓ Generic 500 handler returned safe message without internal details.")


if __name__ == "__main__":
    import pytest as _pytest
    raise SystemExit(_pytest.main([__file__, "-v"]))
