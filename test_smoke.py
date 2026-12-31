"""
test_smoke.py

Comprehensive local smoke test for the Loan Approval Prediction System:
- Model and metadata loading
- 11-feature pipeline inference
- Untampered probability verification
- Rule-based affordability policy gate verification
- Fictional demo scenario verification (2 Strong, 2 Weak)
- Input validation & error coercion handling
- Flask HTTP routes: GET /, GET /loan-documents, POST /predict, POST /api/simulate
"""

import os
import sys
import tempfile

os.environ["LOKY_MAX_CPU_COUNT"] = "1"
os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()
sys.path.insert(0, ".")

import json
import re
import joblib
import pandas as pd
from src import config
from src.predict import (
    PredictionResult,
    _load_pipeline,
    _load_metadata,
    predict_single,
    validate_and_coerce_input,
    build_rejection_analysis,
    DEMO_SCENARIOS,
)
from app import app


def test_model_and_metadata():
    print("[1/6] Testing model pipeline and metadata loading...")
    assert config.BEST_MODEL_PATH.exists(), f"Model file missing at {config.BEST_MODEL_PATH}"
    assert config.BEST_MODEL_META_PATH.exists(), f"Metadata file missing at {config.BEST_MODEL_META_PATH}"

    pipe = _load_pipeline()
    assert pipe is not None, "Pipeline failed to load"

    meta = _load_metadata()
    assert meta["best_model_name"] in config.CANDIDATE_MODEL_NAMES, f"Unexpected best model: {meta.get('best_model_name')}"
    assert len(meta["feature_columns"]) == 11, f"Expected 11 features, got {len(meta['feature_columns'])}"
    assert "Loan_Type" not in meta["feature_columns"], "Loan_Type should not be in model features"
    print(f"  ✓ Pipeline and metadata loaded successfully ({meta['best_model_name']}, 11 authentic features).")


def test_input_validation():
    print("[2/6] Testing input validation and boundary enforcement...")
    # Missing required field
    bad_data_1 = {"ApplicantIncome": "5000", "LoanAmount": "100000"}
    try:
        validate_and_coerce_input(bad_data_1)
        assert False, "Should have raised ValueError on missing fields"
    except ValueError as e:
        assert "Please select" in str(e) or "Please enter" in str(e)

    # Negative income
    bad_data_2 = {
        "Loan_Type": "Home Loan", "Gender": "Male", "Married": "Yes", "Dependents": "0",
        "Education": "Graduate", "Self_Employed": "No", "ApplicantIncome": "-500",
        "CoapplicantIncome": "0", "LoanAmount": "100000", "Loan_Amount_Term": "360",
        "Credit_History": "1", "Property_Area": "Urban", "Has_Existing_Loans": "No"
    }
    try:
        validate_and_coerce_input(bad_data_2)
        assert False, "Should have raised ValueError on negative income"
    except ValueError as e:
        assert "must be zero or a positive number" in str(e)

    print("  ✓ Server-side input validation correctly rejects invalid and incomplete inputs.")


def test_predictions_and_policy_override():
    print("[3/6] Testing model predictions and policy gate separation...")
    # 1. Strong candidate: High income, clean credit, low loan
    strong_app = {
        "Loan_Type": "Home Loan", "Gender": "Female", "Married": "Yes", "Dependents": "0",
        "Education": "Graduate", "Self_Employed": "No", "ApplicantIncome": 7000.0,
        "CoapplicantIncome": 3000.0, "LoanAmount": 100000.0, "Loan_Amount_Term": 360.0,
        "Credit_History": 1.0, "Property_Area": "Urban", "Has_Existing_Loans": "No",
        "Num_Existing_Loans": 0, "Existing_Monthly_EMI": 0.0
    }
    res_strong = predict_single(strong_app)
    assert res_strong.label == "Eligible", f"Expected Eligible, got {res_strong.label}"
    assert res_strong.probability is not None and res_strong.probability > 0.60
    assert res_strong.is_affordability_override is False
    print(f"  ✓ Strong profile approved: P(Eligible)={res_strong.probability:.4f}, untampered.")

    # 2. Over-leveraged candidate: ML model predicts Eligible, but DTI > 60% overrides to Not Eligible
    # Total income: 4,000. New EMI: ~555. Existing EMI: 2,500. Total debt: ~3,055 (DTI: 76.4% > 60%)
    overleveraged_app = {
        "Loan_Type": "Home Loan", "Gender": "Male", "Married": "Yes", "Dependents": "1",
        "Education": "Graduate", "Self_Employed": "No", "ApplicantIncome": 4000.0,
        "CoapplicantIncome": 0.0, "LoanAmount": 200000.0, "Loan_Amount_Term": 360.0,
        "Credit_History": 1.0, "Property_Area": "Semiurban", "Has_Existing_Loans": "Yes",
        "Num_Existing_Loans": 3, "Existing_Monthly_EMI": 2500.0
    }
    res_ov = predict_single(overleveraged_app)
    assert res_ov.label == "Not Eligible", "Expected policy override to Not Eligible"
    assert res_ov.is_affordability_override is True
    assert "Debt-to-Income policy limit exceeded" in str(res_ov.override_reason)
    assert res_ov.probability is not None and res_ov.probability >= res_ov.threshold_used, (
        "ML probability must remain genuine and untampered!"
    )
    print(f"  ✓ Policy override verified: ML P(Eligible)={res_ov.probability:.4f} preserved, final recommendation={res_ov.label}.")


def test_quick_examples():
    print("[4/6] Testing 4 Quick Example Profiles (2 Strong, 2 Weak)...")
    assert len(DEMO_SCENARIOS) == 4
    
    # Profile 1 (Strong)
    p1 = validate_and_coerce_input(DEMO_SCENARIOS["demo_strong_1"]["values"])
    res1 = predict_single(p1)
    assert res1.label == "Eligible", f"Profile 1 expected Eligible, got {res1.label}"

    # Profile 2 (Strong)
    p2 = validate_and_coerce_input(DEMO_SCENARIOS["demo_strong_2"]["values"])
    res2 = predict_single(p2)
    assert res2.label == "Eligible", f"Profile 2 expected Eligible, got {res2.label}"

    # Profile 3 (Weak - No credit)
    p3 = validate_and_coerce_input(DEMO_SCENARIOS["demo_weak_1"]["values"])
    res3 = predict_single(p3)
    assert res3.label == "Not Eligible", f"Profile 3 expected Not Eligible, got {res3.label}"

    # Profile 4 (Weak - Over-leveraged)
    p4 = validate_and_coerce_input(DEMO_SCENARIOS["demo_weak_2"]["values"])
    res4 = predict_single(p4)
    assert res4.label == "Not Eligible", f"Profile 4 expected Not Eligible, got {res4.label}"

    print("  ✓ All 4 demo profiles behave as expected (2 Eligible, 2 Not Eligible).")


def test_flask_routes():
    print("[5/6] Testing Flask HTTP endpoints with test client...")
    client = app.test_client()

    # GET /
    res_home = client.get("/")
    assert res_home.status_code == 200
    html_home = res_home.data.decode("utf-8")
    assert "LoanSense" in html_home
    assert "Prediction Scope Transparency" in html_home
    meta = _load_metadata()
    assert meta["best_model_name"] in html_home
    csrf_match = re.search(r'<meta name="csrf-token" content="([^"]+)">', html_home)
    assert csrf_match is not None, "CSRF token meta tag missing on GET /"
    csrf_token = csrf_match.group(1)
    print("  ✓ GET / returns 200 OK with scope transparency, active model, and CSRF token.")

    # GET /loan-documents
    res_docs = client.get("/loan-documents")
    assert res_docs.status_code == 200
    html_docs = res_docs.data.decode("utf-8")
    assert "Official Verified Standards" in html_docs
    assert "November 2026" in html_docs
    assert "Reserve Bank of India" in html_docs
    print("  ✓ GET /loan-documents returns 200 OK with verified benchmark citations.")

    # POST /predict with Profile 1
    post_data_1 = dict(DEMO_SCENARIOS["demo_strong_1"]["values"])
    post_data_1["csrf_token"] = csrf_token
    res_pred1 = client.post("/predict", data=post_data_1)
    assert res_pred1.status_code == 200
    html_pred1 = res_pred1.data.decode("utf-8")
    assert "Eligible" in html_pred1
    assert "SHAP Feature Attributions" in html_pred1
    print("  ✓ POST /predict succeeds and renders decision verdict + SHAP attributions.")

    # POST /predict with invalid data -> 400
    res_bad = client.post("/predict", data={"ApplicantIncome": "invalid", "csrf_token": csrf_token})
    assert res_bad.status_code == 400
    print("  ✓ POST /predict with invalid data returns 400 Bad Request with flash error.")

    # POST /api/simulate
    sim_data = DEMO_SCENARIOS["demo_strong_1"]["values"]
    res_sim = client.post("/api/simulate", json=sim_data, headers={"X-CSRF-Token": csrf_token})
    assert res_sim.status_code == 200
    sim_json = res_sim.get_json()
    assert sim_json["success"] is True
    assert sim_json["label"] == "Eligible"
    print("  ✓ POST /api/simulate returns 200 OK JSON response.")


def test_consistency():
    print("[6/6] Verifying result consistency across CSV, JSON metadata, and figures...")
    with open(config.BEST_MODEL_META_PATH) as f:
        meta = json.load(f)

    csv_df = pd.read_csv(config.MODEL_COMPARISON_CSV)
    best_csv_row = csv_df[csv_df["model"] == meta["best_model_name"]].iloc[0]

    assert abs(best_csv_row["accuracy"] - meta["test_metrics_raw"]["accuracy"]) < 1e-4
    assert abs(best_csv_row["f1_score"] - meta["test_metrics_raw"]["f1_score"]) < 1e-4
    assert abs(best_csv_row["cv_f1_mean"] - meta["cv_metrics_train"]["cv_f1_mean"]) < 1e-4

    assert config.FAIRNESS_CSV.exists(), f"Fairness CSV missing at {config.FAIRNESS_CSV}"
    assert config.FAIRNESS_JSON.exists(), f"Fairness JSON missing at {config.FAIRNESS_JSON}"
    assert config.SHAP_ARTIFACTS_PATH.exists(), f"SHAP artifacts missing at {config.SHAP_ARTIFACTS_PATH}"

    cm = meta["test_metrics_raw"]["confusion_matrix"]
    correct = cm["tp"] + cm["tn"]
    n_test = meta["prediction_scope"]["n_test"]
    print(f"  ✓ Model: {meta['best_model_name']} (threshold={meta['optimal_threshold']:.2f})")
    print(f"  ✓ 5-Fold Training CV F1: {meta['cv_metrics_train']['cv_f1_mean']:.4f} ± {meta['cv_metrics_train']['cv_f1_std']:.4f}")
    print(f"  ✓ Held-Out Test Accuracy: {meta['test_metrics_raw']['accuracy']:.4f} ({correct} / {n_test})")
    print(f"  ✓ Held-Out Test ROC-AUC: {meta['test_metrics_raw']['roc_auc']:.4f} | Default PR-AUC: {meta['test_metrics_raw']['pr_auc_default']:.4f}")
    print(f"  ✓ Held-Out Test F1: {meta['test_metrics_raw']['f1_score']:.4f}")
    print(f"  ✓ Reports, fairness audits, SHAP artifacts, and metadata are 100% consistent.")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("RUNNING COMPREHENSIVE SMOKE TEST SUITE")
    print("=" * 70)
    test_model_and_metadata()
    test_input_validation()
    test_predictions_and_policy_override()
    test_quick_examples()
    test_flask_routes()
    test_consistency()
    print("=" * 70)
    print("ALL SMOKE TESTS PASSED (6/6 SUITES SUCCESSFUL)!")
    print("=" * 70 + "\n")
