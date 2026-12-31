"""
app.py

Production-hardened Flask web application for the ML Loan Approval Prediction System.

Security & production controls:
- Flask-WTF CSRFProtect on state-changing form & API endpoints
- Flask-Talisman security headers & nonce-based CSP (self + Bootstrap CDN only)
- Secure session cookies (HttpOnly, SameSite=Lax, Secure)
- MAX_CONTENT_LENGTH payload cap
- Flask-Limiter rate limiting (20/min per IP on /predict; Redis via REDIS_URL with in-memory fallback)
- Startup SHA-256 verification of models/best_model_pipeline.joblib before joblib.load
- Generic 500 error handling without leaking tracebacks or applicant inputs
- /healthz readiness endpoint
"""

from __future__ import annotations

import logging

from flask import Flask, flash, jsonify, render_template, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_talisman import Talisman
from flask_wtf.csrf import CSRFError, CSRFProtect
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix

from src import config
from src.finance import compute_affordability
from src.predict import (
    DEMO_SCENARIOS,
    ModelNotFoundError,
    _load_metadata,
    build_rejection_analysis,
    check_training_range_warnings,
    compute_shap_explanation,
    get_model_name,
    get_training_maxima,
    load_report_metrics,
    predict_single,
    validate_and_coerce_input,
    warmup as _warmup_model,
)
from src.security import apply_supplementary_headers, is_origin_allowed
from src.translations import (
    CATEGORICAL_DISPLAY_I18N,
    DEFAULT_LANGUAGE,
    FIELD_LABELS_I18N,
    SUPPORTED_LANGUAGES,
    TRANSLATIONS,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config.update(
    SECRET_KEY=config.SECRET_KEY,
    MAX_CONTENT_LENGTH=config.MAX_CONTENT_LENGTH,
    SESSION_COOKIE_HTTPONLY=config.SESSION_COOKIE_HTTPONLY,
    SESSION_COOKIE_SAMESITE=config.SESSION_COOKIE_SAMESITE,
    SESSION_COOKIE_SECURE=config.SESSION_COOKIE_SECURE,
    TEMPLATES_AUTO_RELOAD=config.FLASK_DEBUG,
    WTF_CSRF_HEADERS=["X-CSRFToken", "X-CSRF-Token"],
    WTF_CSRF_TIME_LIMIT=3600,
    RATELIMIT_STORAGE_URI=config.RATELIMIT_STORAGE_URI,
    RATELIMIT_IN_MEMORY_FALLBACK_ENABLED=True,
    RATELIMIT_HEADERS_ENABLED=True,
)
if not config.FLASK_DEBUG:
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 3600

if config.TRUST_PROXY_COUNT > 0:
    app.wsgi_app = ProxyFix(  # type: ignore[assignment]
        app.wsgi_app,
        x_for=config.TRUST_PROXY_COUNT,
        x_proto=config.TRUST_PROXY_COUNT,
        x_host=config.TRUST_PROXY_COUNT,
    )

if not config.SECRET_KEY_CONFIGURED:
    logger.warning(
        "SECRET_KEY environment variable is not set; using an ephemeral random key "
        "for development. SECRET_KEY is required in production."
    )

# ── Security Extensions ───────────────────────────────────────────────────────
csrf = CSRFProtect(app)

CSP_POLICY = {
    "default-src": "'self'",
    "script-src": ["'self'", *config.BOOTSTRAP_CDN_ORIGINS],
    "style-src": ["'self'", "'unsafe-inline'", *config.BOOTSTRAP_CDN_ORIGINS],
    "font-src": ["'self'", *config.BOOTSTRAP_CDN_ORIGINS],
    "img-src": ["'self'", "data:"],
    "connect-src": "'self'",
    "frame-ancestors": "'none'",
    "base-uri": "'self'",
    "form-action": "'self'",
    "object-src": "'none'",
}

talisman = Talisman(
    app,
    force_https=config.FORCE_HTTPS,
    frame_options="DENY",
    strict_transport_security=True,
    strict_transport_security_max_age=31536000,
    strict_transport_security_include_subdomains=True,
    content_security_policy=CSP_POLICY,
    content_security_policy_nonce_in=["script-src"],
    referrer_policy="strict-origin-when-cross-origin",
    permissions_policy={
        "geolocation": "()",
        "microphone": "()",
        "camera": "()",
        "payment": "()",
        "usb": "()",
    },
    session_cookie_secure=config.SESSION_COOKIE_SECURE,
    session_cookie_http_only=config.SESSION_COOKIE_HTTPONLY,
    session_cookie_samesite=config.SESSION_COOKIE_SAMESITE,
)

limiter = Limiter(
    key_func=get_remote_address,
    app=app,
    default_limits=[config.RATE_LIMIT_GLOBAL],
    storage_uri=config.RATELIMIT_STORAGE_URI,
    in_memory_fallback_enabled=True,
    headers_enabled=True,
    enabled=config.RATE_LIMIT_ENABLED,
)

# ── Eager SHA-256 verification & model warmup (refuses startup on mismatch) ───
_warmup_model(strict=True)


def _get_lang() -> str:
    """Extract the selected language from query params, defaulting to English."""
    lang = request.args.get("lang", DEFAULT_LANGUAGE)
    if lang not in SUPPORTED_LANGUAGES:
        lang = DEFAULT_LANGUAGE
    return lang


def _get_field_labels(lang: str) -> dict:
    """Return field labels for the selected language."""
    return FIELD_LABELS_I18N.get(lang, FIELD_LABELS_I18N["en"])


def _get_cat_display(lang: str) -> dict:
    """Return categorical display labels for the selected language."""
    return CATEGORICAL_DISPLAY_I18N.get(lang, CATEGORICAL_DISPLAY_I18N["en"])


def _model_status():
    """Return (is_ready, model_name_or_error_message, metadata_dict)."""
    try:
        name = get_model_name()
        if not config.BEST_MODEL_PATH.exists():
            raise ModelNotFoundError("Model file missing.")
        meta = _load_metadata()
        return True, name, meta
    except ModelNotFoundError as exc:
        return False, str(exc), {}


def _common_context(lang: str) -> dict:
    """Return the template context dict that every page needs."""
    is_ready, model_name, model_meta = _model_status()
    report_metrics = load_report_metrics()
    return {
        "lang": lang,
        "supported_languages": SUPPORTED_LANGUAGES,
        "tr": TRANSLATIONS.get(lang, TRANSLATIONS["en"]),
        "field_labels": _get_field_labels(lang),
        "cat_display": _get_cat_display(lang),
        "model_ready": is_ready,
        "model_name": model_name,
        "model_info": model_name if is_ready else "Not loaded",
        "model_meta": model_meta,
        "report_metrics": report_metrics,
        "training_maxima": get_training_maxima(),
        "loan_types": config.LOAN_TYPES,
        "loan_type_config": config.LOAN_TYPE_CONFIG,
        "default_assumed_rate": config.DEFAULT_ASSUMED_ANNUAL_RATE,
        "max_total_dti": config.MAX_TOTAL_DTI,
        "benchmark_date": config.BENCHMARK_VERIFICATION_DATE,
        "benchmark_sources": config.BENCHMARK_SOURCES,
        "benchmark_disclaimer": config.BENCHMARK_DISCLAIMER,
    }


def _is_api_request() -> bool:
    return request.path.startswith("/api/")


def _safe_form_values() -> dict:
    """Return submitted form values excluding sensitive control fields like csrf_token."""
    return {k: v for k, v in request.form.items() if k != "csrf_token"}


@app.before_request
def enforce_origin_policy():
    """Reject unauthorized cross-origin requests and handle allowlisted preflights."""
    origin = request.headers.get("Origin")
    if origin:
        allowed, is_cors = is_origin_allowed(origin, request)
        if not allowed:
            logger.warning("Blocked unauthorized cross-origin request on %s", request.path)
            if _is_api_request():
                return jsonify({"success": False, "error": "Cross-origin request forbidden."}), 403
            return "Cross-origin request forbidden.", 403
        if request.method == "OPTIONS":
            if is_cors and _is_api_request():
                return ("", 204)
            return ("", 403)


@app.after_request
def add_supplementary_headers(response):
    """Apply COOP, CORP, strict CORS allowlist, and cache-control headers."""
    return apply_supplementary_headers(response, request)


@app.route("/healthz", methods=["GET"])
@limiter.exempt
def healthz():
    """Liveness/readiness probe endpoint (never logs PII or leaks internals)."""
    is_ready, _, _ = _model_status()
    if is_ready:
        return jsonify({"status": "ok", "model_ready": True}), 200
    return jsonify({"status": "degraded", "model_ready": False}), 503


@app.route("/", methods=["GET"])
def index():
    lang = _get_lang()
    ctx = _common_context(lang)
    return render_template(
        "index.html",
        categorical_choices=config.CATEGORICAL_CHOICES,
        demo_scenarios=DEMO_SCENARIOS,
        form_values={},
        **ctx,
    )


@app.route("/predict", methods=["POST"])
@limiter.limit(config.RATE_LIMIT_PREDICT)
def predict():
    lang = request.form.get("lang", request.args.get("lang", DEFAULT_LANGUAGE))
    if lang not in SUPPORTED_LANGUAGES:
        lang = DEFAULT_LANGUAGE

    ctx = _common_context(lang)
    is_ready = ctx["model_ready"]

    if not is_ready:
        logger.error("Prediction requested while model unavailable.")
        flash("The prediction model isn't available right now. Please try again later.", "error")
        return render_template(
            "index.html",
            categorical_choices=config.CATEGORICAL_CHOICES,
            demo_scenarios=DEMO_SCENARIOS,
            form_values=_safe_form_values(),
            **ctx,
        ), 503

    try:
        applicant = validate_and_coerce_input(request.form)
    except ValueError as exc:
        logger.info("Prediction form validation failed.")
        flash(str(exc), "error")
        return render_template(
            "index.html",
            categorical_choices=config.CATEGORICAL_CHOICES,
            demo_scenarios=DEMO_SCENARIOS,
            form_values=_safe_form_values(),
            **ctx,
        ), 400

    try:
        result = predict_single(applicant)
    except RuntimeError:
        logger.error("Prediction engine failed.")
        flash("Something went wrong while generating a prediction. Please try again.", "error")
        return render_template(
            "index.html",
            categorical_choices=config.CATEGORICAL_CHOICES,
            demo_scenarios=DEMO_SCENARIOS,
            form_values=_safe_form_values(),
            **ctx,
        ), 500

    affordability = compute_affordability(
        applicant_income=float(applicant.get("ApplicantIncome", 0) or 0),
        coapplicant_income=float(applicant.get("CoapplicantIncome", 0) or 0),
        loan_amount=float(applicant.get("LoanAmount", 0) or 0),
        loan_term=float(applicant.get("Loan_Amount_Term", 360) or 360),
        existing_emi=float(applicant.get("Existing_Monthly_EMI", 0) or 0),
        loan_type=str(applicant.get("Loan_Type", "Home Loan")),
    )
    is_home_loan = str(applicant.get("Loan_Type", "")) == "Home Loan"
    range_warnings = check_training_range_warnings(applicant)

    rejection_analysis = (
        build_rejection_analysis(applicant, model_probability=result.probability)
        if result.raw_prediction == 0 else None
    )
    try:
        shap_explanation = compute_shap_explanation(applicant)
    except Exception:
        logger.error("SHAP explanation calculation failed.")
        shap_explanation = None

    return render_template(
        "result.html",
        result=result,
        applicant=applicant,
        affordability=affordability,
        is_home_loan=is_home_loan,
        range_warnings=range_warnings,
        rejection_analysis=rejection_analysis,
        shap_explanation=shap_explanation,
        **ctx,
    )


@app.route("/loan-documents", methods=["GET"])
def loan_documents():
    """Showcases official required documentation, KYC, income proofs, and eligibility checklist for all 6 loan types."""
    lang = _get_lang()
    ctx = _common_context(lang)
    selected_type = request.args.get("type", "Home Loan")
    if selected_type not in config.LOAN_DOCUMENTS_CONFIG:
        selected_type = "Home Loan"
    return render_template(
        "loan_documents.html",
        selected_type=selected_type,
        loan_docs=config.LOAN_DOCUMENTS_CONFIG,
        **ctx,
    )


@app.route("/api/simulate", methods=["POST", "OPTIONS"])
@limiter.limit(config.RATE_LIMIT_API)
def api_simulate():
    """Live JSON endpoint for interactive what-if simulation on the result page."""
    if request.is_json:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"success": False, "error": "Invalid JSON object payload."}), 400
    else:
        data = request.form.to_dict()

    is_ready, _, _ = _model_status()
    if not is_ready:
        return jsonify({"success": False, "error": "Model not available"}), 503

    try:
        applicant = validate_and_coerce_input(data)
        result = predict_single(applicant)
        rejection_analysis = (
            build_rejection_analysis(applicant, model_probability=result.probability)
            if result.raw_prediction == 0 else None
        )
        return jsonify({
            "success": True,
            "label": result.label,
            "raw_prediction": result.raw_prediction,
            "displayed_confidence": result.displayed_confidence,
            "probability": (
                round(result.displayed_confidence / 100.0, 2)
                if result.displayed_confidence is not None else None
            ),
            "inference_ms": result.inference_ms,
            "model_name": result.model_name,
            "range_warnings": check_training_range_warnings(applicant),
            "rejection_analysis": rejection_analysis,
        })
    except ValueError as exc:
        logger.info("Simulation API validation failed.")
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception:
        logger.error("Unexpected error in /api/simulate")
        return jsonify({"success": False, "error": "An internal server error occurred."}), 500


@app.errorhandler(CSRFError)
def handle_csrf_error(_exc):
    logger.warning("CSRF validation failed on %s", request.path)
    if _is_api_request():
        return jsonify({"success": False, "error": "Invalid or missing CSRF token."}), 403
    lang = request.form.get("lang", request.args.get("lang", DEFAULT_LANGUAGE))
    if lang not in SUPPORTED_LANGUAGES:
        lang = DEFAULT_LANGUAGE
    flash("Your session expired or the security token was invalid. Please try again.", "error")
    ctx = _common_context(lang)
    return render_template(
        "index.html",
        categorical_choices=config.CATEGORICAL_CHOICES,
        demo_scenarios=DEMO_SCENARIOS,
        form_values=_safe_form_values(),
        **ctx,
    ), 403


@app.errorhandler(400)
def bad_request(_exc):
    if _is_api_request():
        return jsonify({"success": False, "error": "Bad request."}), 400
    return "Bad request.", 400


@app.errorhandler(403)
def forbidden(_exc):
    if _is_api_request():
        return jsonify({"success": False, "error": "Forbidden."}), 403
    return "Forbidden.", 403


@app.errorhandler(404)
def not_found(_exc):
    if _is_api_request():
        return jsonify({"success": False, "error": "Endpoint not found."}), 404
    lang = _get_lang()
    return render_template("base.html", content_404=True, **_common_context(lang)), 404


@app.errorhandler(413)
def payload_too_large(_exc):
    if _is_api_request():
        return jsonify({"success": False, "error": "Request payload too large."}), 413
    return "Request payload too large.", 413


@app.errorhandler(429)
def too_many_requests(_exc):
    if _is_api_request():
        return jsonify({"success": False, "error": "Too many requests. Please try again later."}), 429
    return "Too many requests. Please wait a moment and try again.", 429


@app.errorhandler(500)
def internal_error(_exc):
    logger.error("Unhandled internal server error on %s", request.path)
    if _is_api_request():
        return jsonify({"success": False, "error": "An internal server error occurred."}), 500
    return "An internal server error occurred.", 500


@app.errorhandler(Exception)
def unhandled_exception(exc):
    if isinstance(exc, HTTPException):
        return exc
    logger.error("Unhandled exception on %s (%s)", request.path, type(exc).__name__)
    if _is_api_request():
        return jsonify({"success": False, "error": "An internal server error occurred."}), 500
    return "An internal server error occurred.", 500


if __name__ == "__main__":
    app.run(debug=config.FLASK_DEBUG, host="127.0.0.1", port=5000)
