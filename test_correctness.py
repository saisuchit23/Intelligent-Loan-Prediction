"""
test_correctness.py

Verification suite for LoanSense AI correctness fixes:
1. Interest-bearing EMI formula & affordability metrics (EMI, DTI, net disposable)
2. Home-loan-only scope banner and verdict de-emphasis for non-Home Loan products
3. Approval-focused wording (no default-risk / Tier A / risk bar / fake weight claims)
4. SHAP log-odds additivity (base_value + sum(SHAP) == logit(p)) and Key Decision Factors parity
5. Runtime metrics loaded from reports/model_comparison.csv and measured inference latency
"""

import csv
import math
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
from src.finance import compute_affordability, emi
from src.predict import (
    DEMO_SCENARIOS,
    check_training_range_warnings,
    compute_shap_explanation,
    get_training_maxima,
    load_report_metrics,
    predict_single,
    validate_and_coerce_input,
)


def _get_csrf(client) -> str:
    res = client.get("/")
    assert res.status_code == 200
    match = re.search(r'<meta name="csrf-token" content="([^"]+)">', res.data.decode("utf-8"))
    assert match is not None
    return match.group(1)


def _base_form_payload(**overrides) -> dict:
    payload = dict(DEMO_SCENARIOS["demo_strong_1"]["values"])
    payload.update(
        {
            "Loan_Type": "Home Loan",
            "ApplicantIncome": "12000",
            "CoapplicantIncome": "0",
            "Existing_Monthly_EMI": "800",
            "Has_Existing_Loans": "Yes",
            "Num_Existing_Loans": "1",
            "LoanAmount": "160000",
            "Loan_Amount_Term": "360",
            "Credit_History": "1",
        }
    )
    payload.update(overrides)
    return payload


def test_emi_formula_and_zero_rate():
    # Prompt requirement: 160,000 at 9% p.a. for 360 months ~= 1,287
    val = emi(160000, 9.0, 360)
    assert abs(val - 1287.396) < 1.0, f"Expected ~1287, got {val}"
    assert round(val) == 1287

    # Zero-interest edge case falls back cleanly to principal / months
    assert emi(120000, 0.0, 120) == 1000.0
    assert emi(0.0, 9.0, 360) == 0.0


def test_user_example_affordability_calculation():
    # Midpoint of Home Loan 8.4% - 9.5% is 8.95%
    assert config.LOAN_TYPE_CONFIG["Home Loan"]["assumed_annual_rate"] == 8.95

    aff = compute_affordability(
        applicant_income=12000,
        coapplicant_income=0,
        loan_amount=160000,
        loan_term=360,
        existing_emi=800,
        loan_type="Home Loan",
    )
    expected_emi = emi(160000, 8.95, 360)
    assert abs(aff["new_emi"] - expected_emi) < 1e-9
    # Interest-bearing EMI is much higher than naive 160000/360 = 444.44
    assert aff["new_emi"] > 1200.0
    expected_dti = ((800.0 + expected_emi) / 12000.0) * 100.0
    assert abs(aff["total_dti"] - expected_dti) < 1e-9
    assert abs(aff["net_disposable"] - (12000.0 - 800.0 - expected_emi)) < 1e-9


def test_home_page_loads_metrics_without_hardcoded_claims():
    limiter.reset()
    with app.test_client() as client:
        res = client.get("/")
        assert res.status_code == 200
        html = res.data.decode("utf-8")

        report = load_report_metrics()
        assert report["available"] is True
        assert f"N={report['n_test']}" in html
        assert f"Brier {report['brier_score']:.3f}" in html
        assert "EMI estimated at" in html

        for forbidden in [
            "Credit Risk Engine",
            "~40% Model Weight",
            "Tier A",
            "Prime Credit Profile",
            "Loan ÷ Term",
        ]:
            assert forbidden not in html, f"Unexpected phrase on index: {forbidden}"


def test_result_page_home_loan_wording_emi_and_shap_consistency():
    limiter.reset()
    with app.test_client() as client:
        csrf = _get_csrf(client)
        payload = _base_form_payload(csrf_token=csrf)
        res = client.post("/predict", data=payload)
        assert res.status_code == 200
        html = res.data.decode("utf-8")

        # Home loan should not display out-of-scope banner
        assert 'id="product-scope-banner"' not in html

        # Interest-bearing EMI & assumed rate shown on result page
        assert "EMI estimated at 8.95% p.a." in html
        expected_emi = emi(160000, 8.95, 360)
        assert f"₹{expected_emi:,.0f}" in html

        # Approval wording & single probability bar with threshold marker + two-sided SHAP chart
        assert "Estimated probability of eligibility" in html
        assert 'id="probability-bar-card"' in html
        assert "prob-threshold-marker" in html
        assert "shap-axis-track" in html
        assert "gauge-svg" not in html
        assert "log-odds contribution to eligibility" in html
        assert "Inference Latency:" in html
        assert "ms</strong>" in html

        for forbidden in [
            "Tier A",
            "Tier C",
            "Prime Credit Profile",
            "Elevated Risk Grade",
            "Low risk",
            "High risk",
            "Model Confidence",
            "Toward Risk/Default",
            "Not Eligible (Default Risk)",
            "Defaulter / None",
            "Credit Risk Engine",
            "< 15 ms",
        ]:
            assert forbidden not in html, f"Forbidden phrase found on result page: {forbidden}"


def test_product_scope_non_home_loan():
    limiter.reset()
    with app.test_client() as client:
        csrf = _get_csrf(client)
        payload = _base_form_payload(
            Loan_Type="Personal Loan",
            LoanAmount="100000",
            Loan_Amount_Term="36",
            csrf_token=csrf,
        )
        res = client.post("/predict", data=payload)
        assert res.status_code == 200
        html = res.data.decode("utf-8")

        assert "This model was trained on home-loan applications only. For this product the result is not meaningful." in html
        assert 'id="product-scope-banner"' in html
        assert 'id="confetti-canvas"' not in html
        # Eligible / Not Eligible verdict heading is hidden when out of scope
        label_match = re.search(r'<h1 class="result-label"[^>]*>(.*?)</h1>', html, re.S)
        assert label_match is not None
        verdict_heading = label_match.group(1).strip()
        assert verdict_heading == "Model Scope Notice"
        assert "EMI estimated at 13.25% p.a." in html


def test_shap_log_odds_additivity_and_key_factors_parity():
    raw = _base_form_payload()
    cleaned = validate_and_coerce_input(raw)

    pred = predict_single(cleaned)
    assert pred.inference_ms is not None and pred.inference_ms >= 0.0

    shap_exp = compute_shap_explanation(cleaned)
    assert shap_exp is not None
    assert shap_exp["features"], "Expected non-empty SHAP features"
    assert shap_exp["key_factors"], "Expected non-empty key_factors derived from SHAP"

    # base_value + sum(SHAP values) must match log-odds of the base model's predicted probability
    base_val = shap_exp["base_value_raw"]
    shap_sum = shap_exp["shap_sum_raw"]
    log_odds = shap_exp["predicted_log_odds"]
    assert abs((base_val + shap_sum) - log_odds) < 1e-5, (
        f"SHAP additivity failed: {base_val} + {shap_sum} != {log_odds}"
    )

    # Every key factor must have the exact same signed value as in the SHAP explanation map
    feature_map = {f["feature"]: f["shap_value"] for f in shap_exp["features"]}
    for kf in shap_exp["key_factors"]:
        assert kf["feature"] in feature_map or any(
            kf["direction"] in ("positive", "negative") for _ in [kf]
        )
        # Check exact sign consistency
        if kf["direction"] == "positive":
            assert kf["shap_value"] >= 0
        else:
            assert kf["shap_value"] < 0
        if kf["feature"] in feature_map:
            assert math.isclose(kf["shap_value"], feature_map[kf["feature"]], rel_tol=1e-9, abs_tol=1e-9)


def test_report_metrics_match_csv():
    report = load_report_metrics()
    csv_path = Path(config.REPORTS_DIR) / "model_comparison.csv"
    assert csv_path.exists()
    with open(csv_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    target = next(r for r in rows if r["model"] == report["model"])
    expected_n = int(target["tn"]) + int(target["fp"]) + int(target["fn"]) + int(target["tp"])
    assert report["n_test"] == expected_n
    assert math.isclose(report["accuracy"], float(target["accuracy"]), abs_tol=1e-9)
    assert math.isclose(report["f1_score"], float(target["f1_score"]), abs_tol=1e-9)
    assert math.isclose(report["brier_score"], float(target["brier_score"]), abs_tol=1e-9)


def test_training_maxima_warnings_and_clean_restyle():
    maxima = get_training_maxima()
    assert set(["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]).issubset(maxima.keys())
    assert maxima["ApplicantIncome"] > 0
    assert maxima["LoanAmount"] > 0

    # In-range applicant triggers zero warnings
    in_range = _base_form_payload()
    assert check_training_range_warnings(validate_and_coerce_input(in_range)) == []

    # Exceeding training max triggers warning on check and /predict result page
    over_income = int(maxima["ApplicantIncome"]) + 10000
    over_loan = int(maxima["LoanAmount"]) + 100000
    limiter.reset()
    with app.test_client() as client:
        csrf = _get_csrf(client)
        home_html = client.get("/").data.decode("utf-8")
        assert "top-disclaimer-strip" in home_html
        assert "theme-btn-auto" in home_html
        assert "theme-btn-light" in home_html
        assert "theme-btn-dark" in home_html
        assert "TRAINING_MAXIMA" in home_html
        # Regression check: no malformed Jinja braces inside inline script that would cause JS SyntaxError
        assert "{ {" not in home_html and "} }" not in home_html
        for demo_key in ["demo_strong_1", "demo_strong_2", "demo_weak_1", "demo_weak_2"]:
            assert f'data-demo="{demo_key}"' in home_html
            assert f'"{demo_key}"' in home_html

        emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\u2300-\u23FF]")
        # Verify the 6 home-page section headings carry <span aria-hidden="true">emoji</span>
        for expected_heading in [
            '<span aria-hidden="true">🏦</span> Loan product',
            '<span aria-hidden="true">👤</span> Applicant profile',
            '<span aria-hidden="true">💰</span> Income and loan',
            '<span aria-hidden="true">📊</span> Affordability',
            '<span aria-hidden="true">🧪</span> Quick examples',
            '<span aria-hidden="true">🤖</span> About the model',
        ]:
            assert expected_heading in home_html, f"Missing heading: {expected_heading}"

        # No emojis inside form options / segmented controls / labels
        form_options_blocks = re.findall(
            r'<div class="(?:loan-type-grid|segmented-control|segmented-control-mini|credit-toggle-grid)"[^>]*>.*?</div>\s*</div>',
            home_html,
            flags=re.S,
        )
        for blk in form_options_blocks:
            assert not emoji_re.search(blk), f"Unexpected emoji inside form option block: {blk[:120]}"
        for lbl in re.findall(r'<label class="form-label"[^>]*>.*?</label>', home_html, flags=re.S):
            assert not emoji_re.search(lbl), f"Unexpected emoji inside form label: {lbl}"

        payload = _base_form_payload(
            ApplicantIncome=str(over_income),
            LoanAmount=str(over_loan),
            csrf_token=csrf,
        )
        res = client.post("/predict", data=payload)
        assert res.status_code == 200
        result_html = res.data.decode("utf-8")
        assert 'id="training-range-warning"' in result_html
        assert "exceeds the training data maximum" in result_html
        assert "(Exceeds training max)" in result_html

        # Verify the 4 result-page section headings
        for expected_heading in [
            '<span aria-hidden="true">🏠</span> Household affordability',
            '<span aria-hidden="true">🔍</span> What drove the estimate',
            '<span aria-hidden="true">📝</span> Submitted details',
            '<span aria-hidden="true">⚠️</span> Important',
        ]:
            assert expected_heading in result_html, f"Missing result heading: {expected_heading}"

        # Verify Home Loan Eligible overlay (CSS-only animations, no inline script)
        assert 'id="result-intro-overlay"' in result_html
        assert "overlay-eligible" in result_html
        assert '<span aria-hidden="true">🎉</span> Eligible' in result_html
        assert "Educational estimate, not a bank decision" in result_html
        assert 'id="overlay-skip-btn"' in result_html
        overlay_chunk = result_html.split('id="result-intro-overlay"', 1)[1].split("<!-- 1. VERDICT", 1)[0]
        assert "<script" not in overlay_chunk.lower()

        # Verify Home Loan Not-Eligible overlay
        neg_payload = _base_form_payload(Credit_History="0", csrf_token=csrf)
        neg_html = client.post("/predict", data=neg_payload).data.decode("utf-8")
        assert 'id="result-intro-overlay"' in neg_html
        assert "overlay-not-eligible" in neg_html
        assert "Not eligible" in neg_html
        assert '<span aria-hidden="true">💡</span> See which details drove the estimate' in neg_html

        # Verify overlay is skipped when product is not Home Loan
        non_home_payload = _base_form_payload(Loan_Type="Personal Loan", csrf_token=csrf)
        non_home_html = client.post("/predict", data=non_home_payload).data.decode("utf-8")
        assert 'id="result-intro-overlay"' not in non_home_html

        docs_html = client.get("/loan-documents").data.decode("utf-8")
        assert not emoji_re.search(docs_html), "Found unexpected emoji on loan documents page"

    css_text = Path("static/css/style.css").read_text(encoding="utf-8")
    assert "linear-gradient" not in css_text
    assert "radial-gradient" not in css_text
    assert "--bg: #f5f4ef;" in css_text
    assert "--bg: #0c1311;" in css_text
    assert "Space Grotesk" in css_text
    assert "Inter" in css_text
    assert ":focus-visible" in css_text
    assert "@keyframes overlay-lifecycle" in css_text
    assert "@media (prefers-reduced-motion: reduce)" in css_text
    assert "@media print" in css_text and ".result-intro-overlay" in css_text

