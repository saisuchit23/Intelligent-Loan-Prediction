"""
app.py

Flask web application for the ML Loan Approval Prediction System.

IMPORTANT: this app is an educational decision-support demo. It never
retrains a model on user input -- it loads the pipeline that
`python -m src.train` already fitted and saved to
models/best_model_pipeline.joblib, and simply calls .predict() /
.predict_proba() on it.

Supports three UI languages: English (en), Hindi (hi), Telugu (te).
The language is selected via a `lang` query parameter and persisted
across requests. The ML model itself is language-agnostic — only the
presentation layer is translated.
"""

from __future__ import annotations

import logging

from flask import Flask, flash, g, jsonify, render_template, request

from src import config
from src.predict import (
    DEMO_SCENARIOS,
    ModelNotFoundError,
    _load_metadata,
    build_rejection_analysis,
    get_model_name,
    predict_single,
    validate_and_coerce_input,
    warmup as _warmup_model,
)
from src.security import (
    apply_security_headers,
    extract_csrf_token,
    get_client_ip,
    get_csp_nonce,
    get_csrf_token,
    is_origin_allowed,
    rate_limiter,
    validate_csrf_token,
)
from src.translations import (
    DEFAULT_LANGUAGE,
    SUPPORTED_LANGUAGES,
    TRANSLATIONS,
    FIELD_LABELS_I18N,
    CATEGORICAL_DISPLAY_I18N,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config.update(
    SECRET_KEY=config.SECRET_KEY,
    MAX_CONTENT_LENGTH=config.MAX_CONTENT_LENGTH,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=config.SESSION_COOKIE_SECURE,
    TEMPLATES_AUTO_RELOAD=config.FLASK_DEBUG,
)
if not config.FLASK_DEBUG:
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 3600

if not config.SECRET_KEY_CONFIGURED:
    logger.warning(
        "SECRET_KEY environment variable is not set or too short; using an ephemeral "
        "random key for this process. Set SECRET_KEY in production."
    )

# ── Eager model warmup ────────────────────────────────────────────────────────
_warmup_model()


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
        "loan_types": config.LOAN_TYPES,
        "loan_type_config": config.LOAN_TYPE_CONFIG,
        "benchmark_date": config.BENCHMARK_VERIFICATION_DATE,
        "benchmark_sources": config.BENCHMARK_SOURCES,
        "benchmark_disclaimer": config.BENCHMARK_DISCLAIMER,
    }


def _is_api_request() -> bool:
    return request.path.startswith("/api/")


def _safe_form_values() -> dict:
    """Return submitted form values excluding sensitive control fields like csrf_token."""
    return {k: v for k, v in request.form.items() if k != "csrf_token"}


@app.context_processor
def inject_security_context():
    """Expose per-request CSP nonce and session-bound CSRF token to all templates."""
    return {
        "csp_nonce": get_csp_nonce(),
        "csrf_token": get_csrf_token,
    }


@app.before_request
def enforce_request_security():
    """Enforce Origin/CORS checks, sliding-window rate limiting, and CSRF protection."""
    get_csp_nonce()

    # 1. Strict Origin / CORS verification
    origin = request.headers.get("Origin")
    if origin:
        allowed, is_cors = is_origin_allowed(origin, request)
        if not allowed:
            logger.warning("Blocked cross-origin request from %s to %s", origin, request.path)
            if _is_api_request():
                return jsonify({"success": False, "error": "Cross-origin request forbidden."}), 403
            return "Cross-origin request forbidden.", 403
        if request.method == "OPTIONS":
            if is_cors and _is_api_request():
                return ("", 204)
            return ("", 403)

    # 2. Sliding-window rate limiting (skip static assets)
    if config.RATE_LIMIT_ENABLED and not request.path.startswith("/static/"):
        client_ip = get_client_ip(request)
        if request.path == "/predict" and request.method == "POST":
            bucket, limit = f"predict:{client_ip}", config.RATE_LIMIT_PREDICT_PER_MIN
        elif _is_api_request():
            bucket, limit = f"api:{client_ip}", config.RATE_LIMIT_API_PER_MIN
        else:
            bucket, limit = f"global:{client_ip}", config.RATE_LIMIT_GLOBAL_PER_MIN

        allowed, remaining, retry_after = rate_limiter.check(bucket, limit=limit, window_seconds=60)
        g.rate_limit_headers = {
            "X-RateLimit-Limit": str(limit),
            "X-RateLimit-Remaining": str(remaining),
        }
        if not allowed:
            logger.warning("Rate limit exceeded for %s on %s", client_ip, request.path)
            if _is_api_request():
                resp = jsonify({"success": False, "error": "Too many requests. Please try again later."})
                resp.status_code = 429
            else:
                resp = app.make_response(("Too many requests. Please wait a moment and try again.", 429))
            resp.headers["Retry-After"] = str(retry_after)
            return resp

    # 3. CSRF protection on state-changing / form & API POST requests
    if request.method == "POST":
        submitted_token = extract_csrf_token(request)
        if not validate_csrf_token(submitted_token):
            logger.warning("CSRF validation failed on %s from %s", request.path, get_client_ip(request))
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


@app.after_request
def add_security_headers(response):
    """Apply CSP, clickjacking, MIME-sniffing, referrer, CORS, and cache headers."""
    rl_headers = getattr(g, "rate_limit_headers", None)
    if rl_headers:
        for k, v in rl_headers.items():
            response.headers[k] = v
    return apply_security_headers(response, request)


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
def predict():
    lang = request.form.get("lang", request.args.get("lang", DEFAULT_LANGUAGE))
    if lang not in SUPPORTED_LANGUAGES:
        lang = DEFAULT_LANGUAGE

    ctx = _common_context(lang)
    is_ready = ctx["model_ready"]
    model_info = ctx["model_info"]

    if not is_ready:
        logger.error("Prediction attempted while model unavailable: %s", model_info)
        flash(
            "The prediction model isn't available right now. Please try again later.",
            "error",
        )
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
        logger.exception("Prediction error")
        flash("Something went wrong while generating a prediction. Please try again.", "error")
        return render_template(
            "index.html",
            categorical_choices=config.CATEGORICAL_CHOICES,
            demo_scenarios=DEMO_SCENARIOS,
            form_values=_safe_form_values(),
            **ctx,
        ), 500

    rejection_analysis = (
        build_rejection_analysis(applicant, model_probability=result.probability)
        if result.raw_prediction == 0 else None
    )

    return render_template(
        "result.html",
        result=result,
        applicant=applicant,
        rejection_analysis=rejection_analysis,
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
            "probability": result.probability,
            "model_name": result.model_name,
            "rejection_analysis": rejection_analysis,
        })
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception:
        logger.exception("Unexpected error in /api/simulate")
        return jsonify({"success": False, "error": "An internal server error occurred."}), 500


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
        return jsonify({"success": False, "error": "Too many requests."}), 429
    return "Too many requests. Please wait a moment and try again.", 429


@app.errorhandler(500)
def internal_error(_exc):
    logger.exception("Unhandled internal server error")
    if _is_api_request():
        return jsonify({"success": False, "error": "An internal server error occurred."}), 500
    return "An internal server error occurred.", 500


if __name__ == "__main__":
    app.run(debug=config.FLASK_DEBUG, host="127.0.0.1", port=5000)
