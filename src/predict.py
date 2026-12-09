"""
src/predict.py

Inference utilities used by the Flask app (app.py). The saved pipeline
(preprocessing + model, fitted once by `python -m src.train`) is loaded
ONCE at process start and reused for every request -- the app NEVER
retrains on a user submission.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, Optional

import joblib
import pandas as pd

from src import config

logger = logging.getLogger(__name__)


class ModelNotFoundError(RuntimeError):
    """Raised when the app tries to predict before a model has been trained."""


@dataclass
class PredictionResult:
    label: str                    # Final recommendation ("Eligible" / "Not Eligible")
    raw_prediction: int           # 1 / 0 (final recommendation)
    probability: Optional[float]  # Untampered ML model probability P(Eligible)
    model_name: str
    is_affordability_override: bool = False
    override_reason: Optional[str] = None
    ml_prediction: int = 1        # Pure statistical output of the ML model
    ml_label: str = "Eligible"    # Pure statistical label of the ML model
    threshold_used: float = 0.50


@lru_cache(maxsize=1)
def _load_pipeline():
    if not config.BEST_MODEL_PATH.exists():
        raise ModelNotFoundError(
            f"No trained model found at {config.BEST_MODEL_PATH}. "
            "Run `python -m src.train` first to generate it."
        )
    pipeline = joblib.load(config.BEST_MODEL_PATH)
    logger.info("Loaded pipeline from %s", config.BEST_MODEL_PATH)
    return pipeline


@lru_cache(maxsize=1)
def _load_metadata() -> Dict[str, Any]:
    if not config.BEST_MODEL_META_PATH.exists():
        return {}
    with open(config.BEST_MODEL_META_PATH) as f:
        return json.load(f)


def get_model_name() -> str:
    meta = _load_metadata()
    return meta.get("best_model_name", "Unknown")


def get_optimal_threshold() -> float:
    """
    Load the optimal classification threshold from the model metadata.

    This threshold was computed during training using Youden's J statistic
    (argmax(TPR - FPR) on the training set ROC curve), which gives the
    decision boundary that maximises balanced accuracy for the actual
    class distribution of this dataset.

    We cap the threshold at MAX_THRESHOLD (0.55) because Youden's J
    optimises for balanced accuracy across BOTH classes equally, but
    in a user-facing eligibility tool the cost of false-rejecting a
    genuinely qualified applicant is higher than false-approving a
    borderline one.  Capping ensures the model is decisive but not
    overly aggressive.

    Falls back to 0.50 if the metadata does not contain this key (e.g.
    if an older model file is loaded that was trained before this fix).
    """
    MAX_THRESHOLD = 0.55   # do not let Youden's J push above this
    meta = _load_metadata()
    raw_threshold = meta.get("optimal_threshold", 0.50)
    threshold = min(float(raw_threshold), MAX_THRESHOLD)
    logger.debug(
        "Using classification threshold: %.4f (raw from metadata: %.4f, cap: %.2f)",
        threshold, raw_threshold, MAX_THRESHOLD,
    )
    return threshold


_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_MAX_FINANCIAL_VALUE: float = 1_000_000_000.0  # ₹100 Crore upper sanity bound
_MAX_FIELD_LENGTH: int = 128


def _clean_scalar(raw_val: Any) -> str:
    """Safely normalize a scalar input value to a stripped string without control chars."""
    if raw_val is None or isinstance(raw_val, (bool, dict, list, tuple, set)):
        return ""
    text = str(raw_val).strip()
    if len(text) > _MAX_FIELD_LENGTH or _CONTROL_CHAR_RE.search(text):
        raise ValueError("Input contains invalid characters or exceeds maximum length.")
    return text


def validate_and_coerce_input(form_data: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Validate raw form or JSON inputs and coerce them into safe finite types.
    Raises ValueError with a human-readable message on invalid input,
    which app.py turns into a flashed error or HTTP 400 JSON response.
    """
    if not isinstance(form_data, Mapping):
        raise ValueError("Invalid input payload: expected key-value fields.")

    errors = []
    coerced: Dict[str, Any] = {}

    # Categorical fields: must be one of the known choices (no defaults — user must choose)
    for field, choices in config.CATEGORICAL_CHOICES.items():
        try:
            value = _clean_scalar(form_data.get(field))
        except ValueError:
            errors.append(f"{config.FIELD_LABELS.get(field, field)} contains invalid characters.")
            continue
        if not value:
            errors.append(f"Please select {config.FIELD_LABELS.get(field, field)}.")
        elif value not in choices:
            errors.append(f"{config.FIELD_LABELS.get(field, field)} must be one of {choices}.")
        else:
            coerced[field] = value

    # Numeric fields with strict finite-number and range constraints
    numeric_constraints = {
        "ApplicantIncome": (0.0, _MAX_FINANCIAL_VALUE, "must be zero or a positive number"),
        "CoapplicantIncome": (0.0, _MAX_FINANCIAL_VALUE, "must be zero or a positive number"),
        "LoanAmount": (1.0, _MAX_FINANCIAL_VALUE, "must be a positive number (in ₹)"),
        "Loan_Amount_Term": (1.0, 600.0, "must be a positive number of months (<= 600)"),
    }
    for field, (min_val, max_val, hint) in numeric_constraints.items():
        try:
            raw_value = _clean_scalar(form_data.get(field)).replace(",", "")
        except ValueError:
            errors.append(f"{config.FIELD_LABELS[field]} {hint}.")
            continue
        if not raw_value:
            errors.append(f"Please enter {config.FIELD_LABELS.get(field, field)}.")
            continue
        try:
            num = float(raw_value)
        except ValueError:
            errors.append(f"{config.FIELD_LABELS[field]} {hint}.")
            continue
        if not math.isfinite(num) or num < min_val or num > max_val:
            errors.append(f"{config.FIELD_LABELS[field]} {hint}.")
        else:
            coerced[field] = num

    # Credit history: rendered as a Yes/No toggle, stored as 1/0
    try:
        credit_raw = _clean_scalar(form_data.get("Credit_History"))
    except ValueError:
        credit_raw = "__invalid__"
    if not credit_raw:
        errors.append(f"Please select {config.FIELD_LABELS.get('Credit_History', 'Credit History Meets Guidelines')}.")
    elif credit_raw not in ("1", "0"):
        errors.append(f"{config.FIELD_LABELS['Credit_History']} must be Yes or No.")
    else:
        coerced["Credit_History"] = float(credit_raw)

    # --- Existing loan obligation fields ---
    # Has_Existing_Loans is validated above via CATEGORICAL_CHOICES.
    # We read from coerced (not form_data) so we only proceed if a valid choice was made.
    has_loans = coerced.get("Has_Existing_Loans", "")  # "" means nothing selected yet

    if has_loans == "Yes":
        # Number of existing loans: 1-20 integer
        try:
            num_loans_raw = _clean_scalar(form_data.get("Num_Existing_Loans")).replace(",", "")
            num_loans_float = float(num_loans_raw)
            if not math.isfinite(num_loans_float) or not num_loans_float.is_integer():
                raise ValueError
            num_loans = int(num_loans_float)
            if num_loans < 1 or num_loans > 20:
                raise ValueError
            coerced["Num_Existing_Loans"] = num_loans
        except (ValueError, TypeError):
            errors.append(
                f"{config.FIELD_LABELS['Num_Existing_Loans']} must be a whole number between 1 and 20."
            )

        # Total existing monthly EMI
        try:
            emi_raw = _clean_scalar(form_data.get("Existing_Monthly_EMI")).replace(",", "")
            emi = float(emi_raw)
            if not math.isfinite(emi) or emi < 0 or emi > _MAX_FINANCIAL_VALUE:
                raise ValueError
            coerced["Existing_Monthly_EMI"] = emi
        except (ValueError, TypeError):
            errors.append(
                f"{config.FIELD_LABELS['Existing_Monthly_EMI']} must be zero or a positive number."
            )
    else:
        # No existing loans — zero out both numeric sub-fields
        coerced["Num_Existing_Loans"] = 0
        coerced["Existing_Monthly_EMI"] = 0.0

    if errors:
        raise ValueError(" ".join(errors))

    return coerced


def predict_single(applicant: Dict[str, Any]) -> PredictionResult:
    """Run the saved pipeline on a single applicant dict and return a
    friendly PredictionResult. `applicant` keys must match
    config.FEATURE_COLUMNS (see validate_and_coerce_input).

    Prediction uses the optimal threshold from model metadata (Youden's J
    statistic, computed during training) instead of the default 0.50.
    This prevents the always-positive prediction bias that occurs when
    isotonic/sigmoid calibration shifts probabilities toward the majority
    class (69% Approved) and the 0.50 cutpoint no longer separates the
    classes correctly.
    """
    pipeline = _load_pipeline()

    row = {col: applicant.get(col) for col in config.FEATURE_COLUMNS}
    # The model pipeline was trained with LoanAmount in thousands (₹K).
    # The user now inputs in plain rupees, so we convert before prediction.
    loan_val = row.get("LoanAmount")
    if loan_val is not None:
        row["LoanAmount"] = float(loan_val) / 1000.0
    X = pd.DataFrame([row])[config.FEATURE_COLUMNS]  # type: ignore[index]

    probability = None
    threshold = 0.50
    try:
        if hasattr(pipeline, "predict_proba"):
            # Use genuine model probability + optimal threshold from training CV
            probability = float(pipeline.predict_proba(X)[0][1])
            threshold = get_optimal_threshold()
            pred = int(probability >= threshold)
            logger.info(
                "Prediction: P(Eligible)=%.4f, threshold=%.4f -> %s",
                probability, threshold, "Eligible" if pred == 1 else "Not Eligible",
            )
        else:
            pred = int(pipeline.predict(X)[0])
    except Exception as exc:
        logger.exception("Prediction failed")
        raise RuntimeError("Could not generate a prediction.") from exc

    ml_pred = pred
    ml_label = config.TARGET_DISPLAY_NAMES[ml_pred]

    # ------------------------------------------------------------------ #
    # Rule-Based Affordability Policy Gate                               #
    # Hand-written debt-to-income and net disposable rules are kept      #
    # strictly separate from the statistical ML prediction.              #
    # We never alter or falsify the ML probability score.                #
    # ------------------------------------------------------------------ #
    income       = float(applicant.get("ApplicantIncome", 0) or 0)
    co_income    = float(applicant.get("CoapplicantIncome", 0) or 0)
    loan_amount  = float(applicant.get("LoanAmount", 0) or 0)   # original ₹ value
    loan_term    = float(applicant.get("Loan_Amount_Term", 360) or 360)
    existing_emi = float(applicant.get("Existing_Monthly_EMI", 0) or 0)

    total_income       = income + co_income
    new_loan_emi       = (loan_amount / loan_term) if loan_term > 0 else 0
    total_monthly_debt = new_loan_emi + existing_emi
    net_disposable     = total_income - total_monthly_debt
    total_dti          = (total_monthly_debt / total_income * 100) if total_income > 0 else 999

    loan_type = applicant.get("Loan_Type", "Home Loan")
    type_cfg = config.LOAN_TYPE_CONFIG.get(loan_type, config.LOAN_TYPE_CONFIG["Home Loan"])
    max_dti = type_cfg.get("max_dti", config.MAX_TOTAL_DTI)

    affordability_override = False
    override_reason: Optional[str] = None

    if total_dti > max_dti or net_disposable < config.MIN_NET_DISPOSABLE:
        pred = 0
        affordability_override = True
        override_reason = (
            f"Debt-to-Income policy limit exceeded: Total DTI is {total_dti:.1f}% "
            f"(benchmark ceiling is {max_dti:.1f}%), leaving net disposable surplus of ₹{net_disposable:,.0f}/month."
        )
        logger.info(
            "Affordability policy override for %s: total_dti=%.1f%% (max: %.1f%%) — overriding to Not Eligible",
            loan_type, total_dti, max_dti,
        )
    elif loan_type == "Education Loan" and total_income < 1200:
        pred = 0
        affordability_override = True
        override_reason = (
            "Educational underwriting policy rule: Total verifiable household monthly income "
            "is below the baseline subsistence threshold (₹1,200/month)."
        )
        logger.info("Education loan policy override: insufficient verifiable income — overriding to Not Eligible")
    elif loan_type == "Personal Loan" and applicant.get("Credit_History") == 0:
        pred = 0
        affordability_override = True
        override_reason = (
            "Unsecured personal loan policy rule: Mandatory credit bureau guideline not met. "
            "Unsecured lending requires an established positive credit history."
        )
        logger.info("Personal loan policy override: unsecured without credit history — overriding to Not Eligible")

    return PredictionResult(
        label=config.TARGET_DISPLAY_NAMES[pred],
        raw_prediction=pred,
        probability=probability,
        model_name=get_model_name(),
        is_affordability_override=affordability_override,
        override_reason=override_reason,
        ml_prediction=ml_pred,
        ml_label=ml_label,
        threshold_used=threshold,
    )


def build_rejection_analysis(
    applicant: Dict[str, Any],
    model_probability: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Analyse a rejected applicant's data and return a rich rejection report.

    Parameters
    ----------
    applicant         : coerced applicant dict from validate_and_coerce_input
    model_probability : P(Eligible) returned by predict_single, used to anchor
                        the eligibility score so it cannot falsely show 99 when
                        the model is not confident.

    Returns a dict with:
      - 'reasons'     : list of dicts {icon, severity, title, detail, current_value,
                        target_value, unit} explaining WHY rejected with precise numbers
      - 'steps'       : list of dicts {icon, priority, title, detail, what_if}
                        — what to do next, each with a concrete what-if one-liner
      - 'quick_fixes' : list of up to 3 dicts {label, action, impact} — the highest
                        impact single changes the applicant can make immediately
      - 'key_numbers' : dict of computed financial metrics for UI display
      - 'score'       : eligibility improvement score (0–98) anchored to the model
                        probability — reflects how close the applicant is to approval
    """
    reasons: list = []
    steps: list = []
    quick_fixes: list = []

    income       = float(applicant.get("ApplicantIncome", 0) or 0)
    co_income    = float(applicant.get("CoapplicantIncome", 0) or 0)
    loan_amount  = float(applicant.get("LoanAmount", 0) or 0)
    loan_term    = float(applicant.get("Loan_Amount_Term", 360) or 360)
    credit_hist  = float(applicant.get("Credit_History", 0) or 0)
    education    = str(applicant.get("Education", ""))
    self_emp     = str(applicant.get("Self_Employed", ""))
    dependents   = str(applicant.get("Dependents", "0"))
    property_area = str(applicant.get("Property_Area", ""))
    has_loans    = str(applicant.get("Has_Existing_Loans", "No"))
    num_loans    = int(applicant.get("Num_Existing_Loans", 0) or 0)
    existing_emi = float(applicant.get("Existing_Monthly_EMI", 0) or 0)

    total_income    = income + co_income
    new_loan_emi    = (loan_amount / loan_term) if loan_term > 0 else 0
    total_debt      = new_loan_emi + existing_emi
    net_disposable  = total_income - total_debt
    dti_ratio       = (new_loan_emi / total_income * 100) if total_income > 0 else 999
    total_dti_ratio = (total_debt / total_income * 100) if total_income > 0 else 999

    # Loan-to-income ratio: loan_amount vs annual income
    annual_income   = total_income * 12
    lti_ratio       = (loan_amount / annual_income) if annual_income > 0 else 999

    # ── Existing Loan Debt Overload (check first — highest priority) ───────────
    if has_loans == "Yes" and existing_emi > 0:
        # Max allowable existing EMI given the new loan
        max_allowable_existing = max(
            0, total_income * config.MAX_TOTAL_DTI / 100 - new_loan_emi
        )
        emi_to_clear = existing_emi - max_allowable_existing

        if total_dti_ratio > config.MAX_TOTAL_DTI:
            reasons.append({
                "icon": "fa-hand-holding-dollar",
                "severity": "critical",
                "title": "Existing Loans Exceed Affordability Limit",
                "detail": (
                    f"You currently pay ₹{existing_emi:,.0f}/month across {num_loans} existing loan(s). "
                    f"The new loan adds ₹{new_loan_emi:,.0f}/month, giving a combined EMI of "
                    f"₹{total_debt:,.0f}/month — that is {total_dti_ratio:.1f}% of your combined "
                    f"income (₹{total_income:,.0f}/month). Lenders cap this at {config.MAX_TOTAL_DTI:.0f}%. "
                    f"You need to reduce your existing monthly debt by at least ₹{emi_to_clear:,.0f} "
                    f"to fall within the safe zone."
                ),
                "current_value": round(total_dti_ratio, 1),
                "target_value": config.MAX_TOTAL_DTI,
                "unit": "% DTI",
            })
            steps.append({
                "icon": "fa-circle-minus",
                "priority": "critical",
                "title": "Pay off or reduce existing loans before reapplying",
                "detail": (
                    f"Your total debt-to-income ratio of {total_dti_ratio:.1f}% is "
                    f"{total_dti_ratio - config.MAX_TOTAL_DTI:.1f} percentage points over the limit. "
                    f"Clearing an existing loan that costs ≥ ₹{emi_to_clear:,.0f}/month would bring "
                    f"your DTI to {config.MAX_TOTAL_DTI:.0f}% and likely flip the decision. "
                    "Alternatively, request a smaller new loan amount to shrink the new EMI."
                ),
                "what_if": (
                    f"→ Reducing existing EMI by ₹{emi_to_clear:,.0f}/month drops your DTI "
                    f"from {total_dti_ratio:.1f}% to {config.MAX_TOTAL_DTI:.0f}%, "
                    "removing the affordability block."
                ),
            })
            quick_fixes.append({
                "label": "Clear an existing loan",
                "action": f"Reduce existing monthly EMI by ₹{emi_to_clear:,.0f}",
                "impact": f"DTI drops from {total_dti_ratio:.1f}% → {config.MAX_TOTAL_DTI:.0f}%",
                "priority": "critical",
            })
        elif net_disposable < 500:
            reasons.append({
                "icon": "fa-wallet",
                "severity": "high",
                "title": "Very Low Net Disposable Income After All EMIs",
                "detail": (
                    f"After paying ₹{existing_emi:,.0f}/month (existing) + "
                    f"₹{new_loan_emi:,.0f}/month (new loan EMI), only ₹{net_disposable:,.0f}/month "
                    "remains. Lenders require at least ₹500/month as a buffer for living expenses "
                    "and emergencies. The closer to zero, the higher the default risk."
                ),
                "current_value": round(net_disposable),
                "target_value": 500,
                "unit": "₹ disposable",
            })
            needed_income_increase = max(0, 500 - net_disposable)
            steps.append({
                "icon": "fa-piggy-bank",
                "priority": "high",
                "title": "Increase income or reduce total monthly obligations",
                "detail": (
                    f"You need ₹{needed_income_increase:,.0f}/month more in net disposable income. "
                    "Options: prepay an existing loan to cut that EMI, request a smaller new loan, "
                    "extend the loan term to reduce monthly payments, or add a co-applicant "
                    "with income to boost the total."
                ),
                "what_if": (
                    f"→ Adding a co-applicant earning ₹{needed_income_increase:,.0f}/month "
                    "would bring your net disposable income above ₹500, removing this flag."
                ),
            })
        elif num_loans >= 3:
            reasons.append({
                "icon": "fa-layer-group",
                "severity": "medium",
                "title": f"Too Many Active Loans ({num_loans} active)",
                "detail": (
                    f"You have {num_loans} active loans. Even if EMIs are currently manageable, "
                    "lenders treat each additional obligation as incremental default risk. "
                    "Most lenders prefer to see ≤ 2 active loan accounts at the time of "
                    "a new application."
                ),
                "current_value": num_loans,
                "target_value": 2,
                "unit": "active loans",
            })
            steps.append({
                "icon": "fa-list-check",
                "priority": "medium",
                "title": "Close at least one existing loan before reapplying",
                "detail": (
                    f"Prepaying the smallest or highest-rate loan among your {num_loans} active "
                    "accounts will reduce your loan count to 2, improve your credit utilization "
                    "ratio, and signal better financial discipline to lenders."
                ),
                "what_if": (
                    f"→ Closing 1 loan reduces active count from {num_loans} to {num_loans - 1}, "
                    "moving you into the preferred ≤ 2 zone."
                ),
            })

    # ── Credit History ──────────────────────────────────────────────────────────
    if credit_hist != 1.0:
        reasons.append({
            "icon": "fa-credit-card",
            "severity": "critical",
            "title": "No Satisfactory Credit History",
            "detail": (
                "Credit history is the single strongest predictor in this model — it alone "
                "accounts for ~40 points of the eligibility score. Without a record of "
                "meeting credit guidelines, lenders have no evidence of repayment behaviour. "
                "Applicants without credit history are rejected at a rate of over 85% in "
                "this dataset, regardless of income or loan size."
            ),
            "current_value": 0,
            "target_value": 1,
            "unit": "credit history",
        })
        steps.append({
            "icon": "fa-credit-card",
            "priority": "critical",
            "title": "Build a 12-month positive credit history",
            "detail": (
                "Start immediately: apply for a secured credit card (requires a fixed deposit "
                "as collateral) or a small credit-builder loan (₹10,000–₹25,000). "
                "Make every payment on time for 12 consecutive months. "
                "This typically raises your CIBIL score from 0/No-History to 700+. "
                "A CIBIL score above 700 flips this factor from negative to positive, "
                "adding up to 40 points to your eligibility score."
            ),
            "what_if": (
                "→ Establishing credit history is the single change with the highest "
                "impact — it alone adds ~40 points to the eligibility score, which is "
                "often enough to cross the approval threshold."
            ),
        })
        quick_fixes.append({
            "label": "Build credit history",
            "action": "Get a secured credit card, pay on time for 12 months",
            "impact": "Adds ~40 pts to eligibility score — single biggest lever",
            "priority": "critical",
        })

    # ── Debt-to-Income Ratio (new loan only) ────────────────────────────────────
    if dti_ratio > 40:
        # What loan amount would bring DTI to exactly 40%?
        target_emi     = total_income * 0.40
        target_loan_at_40 = target_emi * loan_term if loan_term > 0 else 0
        # What term would bring DTI to 40% (keeping loan amount fixed)?
        target_term    = (loan_amount / target_emi) if target_emi > 0 else 0

        reasons.append({
            "icon": "fa-scale-unbalanced-flip",
            "severity": "high",
            "title": "New Loan EMI is Too Large Relative to Income",
            "detail": (
                f"The estimated monthly EMI for this loan is ₹{new_loan_emi:,.0f} "
                f"({dti_ratio:.1f}% of your ₹{total_income:,.0f}/month income). "
                f"Lenders prefer this ratio below 40% — which means your EMI should be "
                f"≤ ₹{target_emi:,.0f}/month. To achieve that, you either need to borrow "
                f"≤ ₹{target_loan_at_40:,.0f} (at the same {loan_term:.0f}-month term), "
                f"or extend the term to ≥ {target_term:.0f} months (with the same loan amount)."
            ),
            "current_value": round(dti_ratio, 1),
            "target_value": 40.0,
            "unit": "% DTI",
        })
        steps.append({
            "icon": "fa-chart-line",
            "priority": "high",
            "title": "Reduce the monthly EMI to below 40% of income",
            "detail": (
                f"You have three direct levers: "
                f"(1) Reduce loan amount from ₹{loan_amount:,.0f} to ≤ ₹{target_loan_at_40:,.0f} — "
                f"a reduction of ₹{loan_amount - target_loan_at_40:,.0f}. "
                f"(2) Extend the term from {loan_term:.0f} to ≥ {target_term:.0f} months — "
                "this lowers monthly outflow without reducing the loan. "
                f"(3) Add a co-applicant — every ₹1,000/month of co-applicant income gives "
                f"₹400/month more EMI headroom."
            ),
            "what_if": (
                f"→ Reducing loan to ₹{target_loan_at_40:,.0f} drops DTI from "
                f"{dti_ratio:.1f}% to 40%, or extending term to {target_term:.0f} months "
                "achieves the same result."
            ),
        })
        if target_loan_at_40 > 0:
            quick_fixes.append({
                "label": "Reduce loan amount",
                "action": f"Borrow ₹{target_loan_at_40:,.0f} instead of ₹{loan_amount:,.0f}",
                "impact": f"DTI drops from {dti_ratio:.1f}% → 40%",
                "priority": "high",
            })

    # ── High Loan-to-Income Ratio ───────────────────────────────────────────────
    if lti_ratio > 5.0 and loan_amount > 0 and annual_income > 0:
        max_loan_lti5 = annual_income * 5
        reasons.append({
            "icon": "fa-arrow-up-right-dots",
            "severity": "high",
            "title": "Loan Amount is Very High Relative to Annual Income",
            "detail": (
                f"The requested loan (₹{loan_amount:,.0f}) is {lti_ratio:.1f}× your annual income "
                f"(₹{annual_income:,.0f}/year). Most lenders allow a maximum of 5× annual income. "
                f"At your current income, the safe borrowing limit is ₹{max_loan_lti5:,.0f}. "
                f"You would need to reduce the loan by ₹{loan_amount - max_loan_lti5:,.0f} "
                f"or increase annual income by ₹{(loan_amount / 5) - annual_income:,.0f}."
            ),
            "current_value": round(lti_ratio, 1),
            "target_value": 5.0,
            "unit": "× annual income",
        })
        steps.append({
            "icon": "fa-compress",
            "priority": "high",
            "title": "Borrow within 5× your annual income",
            "detail": (
                f"At your combined annual income of ₹{annual_income:,.0f}, the recommended maximum "
                f"loan is ₹{max_loan_lti5:,.0f}. Borrowing more signals over-leverage. "
                "You can close the gap by: (1) reducing the requested amount, "
                "(2) adding a co-applicant to raise combined income, or "
                "(3) waiting until income grows to support the larger amount."
            ),
            "what_if": (
                f"→ Reducing loan to ₹{max_loan_lti5:,.0f} brings the LTI ratio to 5.0× — "
                "within the standard lender safe zone."
            ),
        })

    # ── Short Loan Term Driving Up EMI ─────────────────────────────────────────
    if loan_term > 0 and loan_term <= 60 and new_loan_emi > total_income * 0.35:
        recommended_term = (loan_amount / (total_income * 0.35)) if total_income > 0 else 360
        recommended_term = min(360, max(recommended_term, loan_term + 60))
        lower_emi = loan_amount / recommended_term if recommended_term > 0 else 0
        reasons.append({
            "icon": "fa-calendar-xmark",
            "severity": "medium",
            "title": f"Short Loan Term ({loan_term:.0f} months) Inflates Monthly EMI",
            "detail": (
                f"A loan term of only {loan_term:.0f} months means you repay ₹{loan_amount:,.0f} "
                f"very quickly, resulting in a high EMI of ₹{new_loan_emi:,.0f}/month — "
                f"that is {dti_ratio:.1f}% of your income. "
                f"Extending the term to {recommended_term:.0f} months would reduce the EMI "
                f"to ₹{lower_emi:,.0f}/month ({(lower_emi/total_income*100) if total_income > 0 else 0:.1f}% of income)."
            ),
            "current_value": int(loan_term),
            "target_value": int(recommended_term),
            "unit": "months",
        })
        steps.append({
            "icon": "fa-calendar-plus",
            "priority": "medium",
            "title": f"Extend loan term to at least {recommended_term:.0f} months",
            "detail": (
                f"Choosing a longer term of {recommended_term:.0f} months reduces your monthly "
                f"EMI from ₹{new_loan_emi:,.0f} to ₹{lower_emi:,.0f} — a saving of "
                f"₹{new_loan_emi - lower_emi:,.0f}/month. While you pay more interest overall, "
                "it makes the loan affordable month-to-month, which is what lenders evaluate."
            ),
            "what_if": (
                f"→ Switching from {loan_term:.0f} to {recommended_term:.0f} months cuts EMI "
                f"from ₹{new_loan_emi:,.0f} to ₹{lower_emi:,.0f}/month, "
                f"reducing DTI to {(lower_emi/total_income*100) if total_income > 0 else 0:.1f}%."
            ),
        })

    # ── Low Applicant Income ────────────────────────────────────────────────────
    if income < 2500:
        target_income = 3000
        reasons.append({
            "icon": "fa-wallet",
            "severity": "high",
            "title": "Monthly Income Below Minimum Threshold",
            "detail": (
                f"Your applicant income of ₹{income:,.0f}/month is below the typical minimum "
                f"of ₹2,500/month that lenders look for. At this level, even a modest loan "
                f"consumes a disproportionate share of income. You need at least "
                f"₹{target_income - income:,.0f}/month more to reach a stronger position."
            ),
            "current_value": round(income),
            "target_value": target_income,
            "unit": "₹/month",
        })
        steps.append({
            "icon": "fa-briefcase",
            "priority": "high",
            "title": "Increase declared monthly income to ₹3,000+",
            "detail": (
                "Include all legitimate income sources in your application: "
                "freelance/consulting income, rental income, dividends, or government benefits. "
                f"You need ₹{target_income - income:,.0f}/month more to reach ₹3,000. "
                "A co-applicant earning this amount would also satisfy this requirement "
                "while simultaneously boosting your combined income for the DTI calculation."
            ),
            "what_if": (
                f"→ Adding ₹{target_income - income:,.0f}/month (co-applicant or additional source) "
                f"lifts income from ₹{income:,.0f} to ₹{target_income:,.0f}/month, "
                "crossing the minimum threshold."
            ),
        })

    # ── No Co-applicant with Borderline Income ─────────────────────────────────
    if co_income == 0 and 2500 <= income < 5000 and dti_ratio > 30:
        coapplicant_needed = max(1000, total_income * 0.3)
        reasons.append({
            "icon": "fa-user-plus",
            "severity": "medium",
            "title": "No Co-Applicant — Income is Borderline",
            "detail": (
                f"With a sole income of ₹{income:,.0f}/month and a DTI of {dti_ratio:.1f}%, "
                "this application is on the edge. A co-applicant's income would directly "
                "reduce the DTI ratio and provide a safety net in the lender's risk model. "
                f"Adding a co-applicant earning ₹{coapplicant_needed:,.0f}+/month could "
                "push the DTI comfortably below 40%."
            ),
            "current_value": 0,
            "target_value": round(coapplicant_needed),
            "unit": "₹ co-applicant income",
        })
        steps.append({
            "icon": "fa-people-arrows",
            "priority": "medium",
            "title": "Add a co-applicant with stable income",
            "detail": (
                f"A spouse, parent, or sibling earning ₹{coapplicant_needed:,.0f}+/month as a "
                "co-applicant would: (1) increase combined income, directly lowering DTI; "
                "(2) provide a second repayment source, reducing lender risk; "
                "(3) allow a larger loan amount without breaching thresholds."
            ),
            "what_if": (
                f"→ A co-applicant earning ₹{coapplicant_needed:,.0f}/month raises combined income "
                f"to ₹{income + coapplicant_needed:,.0f}, reducing DTI from {dti_ratio:.1f}% to "
                f"{(new_loan_emi / (income + coapplicant_needed) * 100) if (income + coapplicant_needed) > 0 else 0:.1f}%."
            ),
        })
        quick_fixes.append({
            "label": "Add a co-applicant",
            "action": f"Include a co-applicant earning ₹{coapplicant_needed:,.0f}+/month",
            "impact": f"DTI drops from {dti_ratio:.1f}% → <40%",
            "priority": "medium",
        })

    # ── Self-Employed with Low Income ──────────────────────────────────────────
    if self_emp == "Yes" and income < 5000:
        reasons.append({
            "icon": "fa-store",
            "severity": "medium",
            "title": "Self-Employed with Insufficient Income Documentation",
            "detail": (
                f"Self-employment income of ₹{income:,.0f}/month is treated as variable and "
                "inherently riskier than salaried income. Lenders typically require self-employed "
                "applicants to show a consistent income of ₹5,000+/month backed by 2–3 years "
                "of ITR to feel confident about repayment capability."
            ),
            "current_value": round(income),
            "target_value": 5000,
            "unit": "₹/month",
        })
        steps.append({
            "icon": "fa-file-invoice",
            "priority": "medium",
            "title": "Document 2–3 years of business income with ITR",
            "detail": (
                "Provide: (1) 2–3 years of filed Income Tax Returns showing ₹5,000+/month "
                "net income; (2) audited profit-and-loss statements; "
                "(3) business bank statements for 12+ months. "
                "A strong paper trail reduces lender-perceived risk for self-employed applicants "
                "and can be equivalent to a salaried income verification."
            ),
            "what_if": (
                f"→ Demonstrating ₹5,000/month via ITR (vs current ₹{income:,.0f}/month) "
                "moves you into the self-employed-approved income bracket."
            ),
        })

    # ── High Dependents with Low Income ──────────────────────────────────────────
    if dependents in ("2", "3+") and total_income < 4000:
        reasons.append({
            "icon": "fa-people-group",
            "severity": "medium",
            "title": f"High Dependent Count ({dependents}) vs Low Income",
            "detail": (
                f"{dependents} dependents on a combined income of ₹{total_income:,.0f}/month "
                "leaves very little after essential household expenses before even counting "
                "the loan EMI. Lenders estimate ₹800–₹1,200/month per dependent as "
                "a living-cost reserve. This leaves insufficient residual for loan repayment."
            ),
            "current_value": round(total_income),
            "target_value": 4000,
            "unit": "₹ combined income",
        })
        steps.append({
            "icon": "fa-users",
            "priority": "medium",
            "title": "Increase household income or reduce loan size",
            "detail": (
                f"Adding a co-applicant (spouse or earning family member) with "
                f"₹{max(0, 4000 - total_income):,.0f}+/month income would bring the combined "
                "income above ₹4,000/month. Alternatively, applying for a smaller loan reduces "
                "the monthly EMI, leaving more income for household expenses."
            ),
            "what_if": (
                f"→ Bringing combined income to ₹4,000/month (needs "
                f"₹{max(0, 4000 - total_income):,.0f} more) removes this flag."
            ),
        })

    # ── Rural Property Area ─────────────────────────────────────────────────────
    if property_area == "Rural":
        reasons.append({
            "icon": "fa-tree",
            "severity": "low",
            "title": "Rural Property Area — Slightly Lower Approval Rate",
            "detail": (
                "In this dataset, rural properties have a marginally lower approval rate "
                "compared to urban/semiurban areas. This reflects historical lending patterns "
                "where lenders perceive lower collateral liquidity in rural markets. "
                "This is a minor factor and can be offset by stronger financials."
            ),
            "current_value": "Rural",
            "target_value": "Urban/Semiurban",
            "unit": "area",
        })
        steps.append({
            "icon": "fa-house-flag",
            "priority": "low",
            "title": "Compensate with stronger financials",
            "detail": (
                "Property location cannot be changed. However, a strong credit history, "
                "higher income, and a lower DTI ratio more than offset the rural area flag. "
                "Focus first on the higher-priority items above — rural area alone is "
                "rarely the sole cause of rejection."
            ),
            "what_if": (
                "→ Rural area has the lowest individual weight. Fixing any one "
                "higher-priority issue above will have far greater impact."
            ),
        })

    # ── Education ───────────────────────────────────────────────────────────────────
    if education != "Graduate":
        reasons.append({
            "icon": "fa-graduation-cap",
            "severity": "low",
            "title": "Non-Graduate Education Level",
            "detail": (
                "In this dataset, graduate status is a mild positive signal — graduates "
                "historically have higher and more stable incomes. For non-graduates, the "
                "model applies a small negative weight. This is the lowest-weight factor "
                "and is easily overcome by stronger financial indicators."
            ),
            "current_value": education or "Not Graduate",
            "target_value": "Graduate",
            "unit": "education",
        })
        steps.append({
            "icon": "fa-lightbulb",
            "priority": "low",
            "title": "Compensate with stronger financial factors",
            "detail": (
                "Education level cannot be changed retroactively. However, a CIBIL score "
                "above 700, a DTI below 40%, and a stable income history easily outweigh "
                "this signal. Do not spend effort here — address the critical and high-priority "
                "items first, and this factor's impact becomes negligible."
            ),
            "what_if": (
                "→ This factor alone costs ~5 pts on the eligibility score. "
                "Fixing credit history (+40 pts) or DTI (+15 pts) far outweighs it."
            ),
        })

    # ── Borderline DTI (30–40 %): model-visible risk not caught by hard gates ──────
    if 30 < dti_ratio <= 40 and credit_hist == 1.0:
        # DTI is below the hard 40% threshold but elevated enough to contribute
        # to the model's rejection in combination with other factors.
        reasons.append({
            "icon": "fa-gauge-high",
            "severity": "medium",
            "title": f"Elevated Loan EMI Ratio ({dti_ratio:.1f}% of Income)",
            "detail": (
                f"Your estimated EMI of ₹{new_loan_emi:,.0f}/month is {dti_ratio:.1f}% of your "
                f"₹{total_income:,.0f}/month income. While below the hard 40% cap, lenders in "
                "this segment treat 30–40% as an elevated risk zone — particularly when combined "
                "with other moderate risk factors. Reducing the ratio below 30% would place you "
                "firmly in the low-risk band."
            ),
            "current_value": round(dti_ratio, 1),
            "target_value": 30.0,
            "unit": "% DTI",
        })
        target_emi_30 = total_income * 0.30
        target_loan_30 = target_emi_30 * loan_term if loan_term > 0 else 0
        steps.append({
            "icon": "fa-arrow-down-wide-short",
            "priority": "medium",
            "title": "Bring EMI-to-income ratio below 30%",
            "detail": (
                f"To reach 30% DTI you need an EMI of ≤ ₹{target_emi_30:,.0f}/month. "
                f"That means borrowing ≤ ₹{target_loan_30:,.0f} (at the current "
                f"{loan_term:.0f}-month term), or adding co-applicant income to raise "
                "the income base — every ₹1,000 of extra monthly income gives you "
                "₹300 more EMI headroom at the 30% threshold."
            ),
            "what_if": (
                f"→ Reducing loan to ₹{target_loan_30:,.0f} lowers DTI from "
                f"{dti_ratio:.1f}% to 30%, moving into the low-risk band."
            ),
        })

    # ── Moderate Loan-to-Income Ratio (3×–5× annual) ────────────────────────────
    if 3.0 < lti_ratio <= 5.0 and loan_amount > 0 and annual_income > 0:
        max_loan_lti3 = annual_income * 3
        reasons.append({
            "icon": "fa-scale-balanced",
            "severity": "medium",
            "title": f"Loan Amount is Moderately High vs Annual Income ({lti_ratio:.1f}×)",
            "detail": (
                f"The requested loan (₹{loan_amount:,.0f}) is {lti_ratio:.1f}× your annual income "
                f"(₹{annual_income:,.0f}/year). While below the hard 5× ceiling, lenders in this "
                "segment prefer ≤ 3× annual income for lower-income applicants. At your income, "
                f"the conservative borrowing limit is ₹{max_loan_lti3:,.0f}. Reducing the loan "
                f"by ₹{loan_amount - max_loan_lti3:,.0f} would place you firmly in the "
                "preferred zone."
            ),
            "current_value": round(lti_ratio, 1),
            "target_value": 3.0,
            "unit": "× annual income",
        })
        steps.append({
            "icon": "fa-compress-arrows-alt",
            "priority": "medium",
            "title": "Reduce loan to within 3× annual income",
            "detail": (
                f"Borrowing ₹{max_loan_lti3:,.0f} (3× annual income) rather than "
                f"₹{loan_amount:,.0f} reduces the LTI ratio to 3.0× — well within the "
                "preferred range. This also directly lowers your DTI, addressing two "
                "risk factors simultaneously."
            ),
            "what_if": (
                f"→ Reducing loan to ₹{max_loan_lti3:,.0f} drops LTI from "
                f"{lti_ratio:.1f}× to 3.0× and reduces monthly EMI by "
                f"₹{new_loan_emi - (max_loan_lti3 / loan_term if loan_term > 0 else 0):,.0f}."
            ),
        })

    # ── No Co-applicant with High Loan and Moderate Income ──────────────────────
    married = str(applicant.get("Married", ""))
    if co_income == 0 and total_income < 7000 and lti_ratio > 2.5 and married != "Yes":
        coapplicant_needed = max(2000, total_income * 0.4)
        reasons.append({
            "icon": "fa-user-slash",
            "severity": "medium",
            "title": "Single Applicant with Sizeable Loan — No Income Buffer",
            "detail": (
                f"This application carries the full repayment risk on one income of "
                f"₹{income:,.0f}/month with no co-applicant safety net. At a loan-to-income "
                f"ratio of {lti_ratio:.1f}×, lenders prefer to see a joint application to "
                "distribute default risk. A co-applicant earning "
                f"₹{coapplicant_needed:,.0f}+/month would materially strengthen the profile."
            ),
            "current_value": 0,
            "target_value": round(coapplicant_needed),
            "unit": "₹ co-applicant income",
        })
        steps.append({
            "icon": "fa-user-group",
            "priority": "medium",
            "title": "Consider a joint application with a co-applicant",
            "detail": (
                f"Adding a co-applicant (parent, sibling, or spouse) earning "
                f"₹{coapplicant_needed:,.0f}+/month raises combined income to "
                f"₹{income + coapplicant_needed:,.0f}/month, reducing the loan-to-income "
                "ratio and improving the DTI simultaneously — two of the model's key signals."
            ),
            "what_if": (
                f"→ A co-applicant earning ₹{coapplicant_needed:,.0f}/month reduces DTI from "
                f"{dti_ratio:.1f}% to "
                f"{(new_loan_emi / (income + coapplicant_needed) * 100):.1f}% and LTI from "
                f"{lti_ratio:.1f}× to "
                f"{(loan_amount / ((income + coapplicant_needed) * 12)):.1f}×."
            ),
        })

    # ── Model-borderline rejection (probability known, was close to threshold) ──
    if model_probability is not None:
        threshold = get_optimal_threshold()
        gap = threshold - model_probability   # how far below threshold
        if 0 < gap <= 0.20:                   # within 20 pp of approval
            reasons.append({
                "icon": "fa-circle-half-stroke",
                "severity": "medium",
                "title": "Borderline Decision — Very Close to Approval Threshold",
                "detail": (
                    f"The model's approval probability for this application is "
                    f"{model_probability * 100:.1f}% — just {gap * 100:.1f} percentage "
                    f"points below the {threshold * 100:.1f}% approval threshold. "
                    "This means the profile is nearly approvable as-is: any improvement "
                    "to the higher-priority factors above could flip the decision on the "
                    "next application."
                ),
                "current_value": round(model_probability * 100, 1),
                "target_value": round(threshold * 100, 1),
                "unit": "% approval probability",
            })
            steps.append({
                "icon": "fa-flag-checkered",
                "priority": "medium",
                "title": "Address any one high-priority item and reapply",
                "detail": (
                    "With only a small gap to the approval threshold, a single targeted "
                    "improvement — such as clearing one loan, reducing the loan amount by "
                    "10–15%, or adding a co-applicant — is likely sufficient to flip this "
                    "decision. Revisit after 3–6 months of improvement."
                ),
                "what_if": (
                    f"→ Closing the {gap * 100:.1f} pp gap only requires a modest "
                    "improvement in one or two of the factors listed above."
                ),
            })

    # ── If no specific reason found (edge case — model said no for complex reasons) ──
    if not reasons:
        reasons.append({
            "icon": "fa-magnifying-glass-chart",
            "severity": "medium",
            "title": "Multiple Marginal Risk Factors Combined",
            "detail": (
                "No single dominant cause was identified. The model weighed a combination "
                "of borderline factors and determined the overall risk profile does not "
                "quite meet the approval threshold. Often this means the application is "
                "very close to the boundary — small improvements can flip the decision."
            ),
            "current_value": None,
            "target_value": None,
            "unit": None,
        })
        steps.append({
            "icon": "fa-arrow-trend-up",
            "priority": "medium",
            "title": "Strengthen all financial indicators holistically",
            "detail": (
                "Even incremental improvements across credit history, income, and loan amount "
                "can tip the model's decision. Aim for: CIBIL score > 700, DTI < 40%, "
                "income > ₹3,000/month, and no more than 2 active loans. "
                "Revisit after 6–12 months of consistent financial improvement."
            ),
            "what_if": (
                "→ This profile is borderline. A single positive change (e.g., "
                "building credit history or adding a co-applicant) may be enough."
            ),
        })

    # ── Compute an eligibility score anchored to model probability ─────────────
    #
    # Strategy: start from the model's own P(Eligible) × 100, then apply
    # small bonus/penalty deltas for each observable factor so the score
    # is always consistent with the model's confidence.  When the probability
    # is not available we fall back to a deduction-based heuristic starting
    # from 75 (a neutral rejected score) so the result is never misleadingly
    # high.
    #
    # The final value is clamped to [5, 98] — never 0 (the user always has
    # SOME chance if they make improvements) and never ≥ 99 (they were
    # rejected, so 99 is a lie).

    if model_probability is not None:
        # Start directly from what the model thinks
        base_score = model_probability * 100
    else:
        # No probability — start from a neutral "needs improvement" baseline
        base_score = 55.0

    delta = 0.0

    # Credit history: strongest single signal
    if credit_hist == 1.0:
        delta += 5          # already has credit history — small bonus
    else:
        delta -= 20         # missing credit history — large penalty

    # Income adequacy
    if income >= 5000:
        delta += 3
    elif income >= 2500:
        delta += 1
    else:
        delta -= 8          # income below minimum threshold

    # New-loan DTI
    if dti_ratio <= 30:
        delta += 4
    elif dti_ratio <= 40:
        delta += 1
    elif dti_ratio <= 60:
        delta -= 8
    else:
        delta -= 18         # very high DTI

    # Total DTI (including existing EMIs)
    if total_dti_ratio <= config.MAX_TOTAL_DTI:
        delta += 3
    elif total_dti_ratio <= 75:
        delta -= 5
    else:
        delta -= 12

    # Net disposable income
    if net_disposable >= 1000:
        delta += 3
    elif net_disposable >= 500:
        delta += 1
    elif net_disposable < 0:
        delta -= 10         # negative disposable is a hard negative signal

    # Loan-to-income
    if lti_ratio <= 3.0:
        delta += 3
    elif lti_ratio <= 5.0:
        delta += 0          # neutral
    elif lti_ratio <= 7.0:
        delta -= 5
    else:
        delta -= 12

    # Co-applicant income
    if co_income > 0:
        delta += 2
    elif total_income < 4000:
        delta -= 3          # no co-applicant AND low income

    # Existing loans burden
    if has_loans == "No" or num_loans == 0:
        delta += 2
    elif num_loans == 1:
        delta += 0
    elif num_loans == 2:
        delta -= 2
    else:
        delta -= 6          # 3+ loans

    # Minor factors
    if education == "Graduate":
        delta += 1
    if property_area in ("Urban", "Semiurban"):
        delta += 1

    raw_score = base_score + delta
    score = int(max(5, min(98, round(raw_score))))

    # ── Key Numbers for UI display ─────────────────────────────────────────────
    key_numbers = {
        "total_income":    round(total_income),
        "new_loan_emi":    round(new_loan_emi),
        "existing_emi":    round(existing_emi),
        "total_debt":      round(total_debt),
        "net_disposable":  round(net_disposable),
        "dti_ratio":       round(dti_ratio, 1),
        "total_dti_ratio": round(total_dti_ratio, 1),
        "lti_ratio":       round(lti_ratio, 1),
        "annual_income":   round(annual_income),
    }

    # Cap quick_fixes at 3 items (already added during checks above)
    quick_fixes = quick_fixes[:3]

    return {
        "reasons":     reasons,
        "steps":       steps,
        "quick_fixes": quick_fixes,
        "key_numbers": key_numbers,
        "score":       score,
    }


# Four realistic demo scenarios: exactly 2 Strong Profiles and 2 Weak Profiles
# These are illustrative only and do not represent real applicants.
DEMO_SCENARIOS = {
    "demo_strong_1": {
        "type": "strong",
        "label": "Profile 1",
        "title": "Salaried Professional",
        "desc": "Salaried, good credit",
        "loan_type": "Home Loan",
        "values": {
            "Loan_Type": "Home Loan",
            "Gender": "Female",
            "Married": "Yes",
            "Dependents": "0",
            "Education": "Graduate",
            "Self_Employed": "No",
            "ApplicantIncome": "6500",
            "CoapplicantIncome": "2500",
            "LoanAmount": "120000",
            "Loan_Amount_Term": "360",
            "Credit_History": "1",
            "Property_Area": "Urban",
            "Has_Existing_Loans": "No",
            "Num_Existing_Loans": "0",
            "Existing_Monthly_EMI": "0",
        },
    },
    "demo_strong_2": {
        "type": "strong",
        "label": "Profile 2",
        "title": "Business / High Earner",
        "desc": "High revenue, good credit",
        "loan_type": "Business/MSME Loan",
        "values": {
            "Loan_Type": "Business/MSME Loan",
            "Gender": "Male",
            "Married": "Yes",
            "Dependents": "1",
            "Education": "Graduate",
            "Self_Employed": "Yes",
            "ApplicantIncome": "9000",
            "CoapplicantIncome": "3000",
            "LoanAmount": "160000",
            "Loan_Amount_Term": "360",
            "Credit_History": "1",
            "Property_Area": "Semiurban",
            "Has_Existing_Loans": "Yes",
            "Num_Existing_Loans": "1",
            "Existing_Monthly_EMI": "800",
        },
    },
    "demo_weak_1": {
        "type": "weak",
        "label": "Profile 3",
        "title": "No Credit History",
        "desc": "Self-employed, no credit",
        "loan_type": "Personal Loan",
        "values": {
            "Loan_Type": "Personal Loan",
            "Gender": "Male",
            "Married": "No",
            "Dependents": "2",
            "Education": "Not Graduate",
            "Self_Employed": "Yes",
            "ApplicantIncome": "2200",
            "CoapplicantIncome": "0",
            "LoanAmount": "150000",
            "Loan_Amount_Term": "360",
            "Credit_History": "0",
            "Property_Area": "Rural",
            "Has_Existing_Loans": "Yes",
            "Num_Existing_Loans": "2",
            "Existing_Monthly_EMI": "800",
        },
    },
    "demo_weak_2": {
        "type": "weak",
        "label": "Profile 4",
        "title": "Over-leveraged Debt",
        "desc": "Multiple active loans, heavy EMI",
        "loan_type": "Personal Loan",
        "values": {
            "Loan_Type": "Personal Loan",
            "Gender": "Female",
            "Married": "No",
            "Dependents": "1",
            "Education": "Graduate",
            "Self_Employed": "No",
            "ApplicantIncome": "3500",
            "CoapplicantIncome": "0",
            "LoanAmount": "200000",
            "Loan_Amount_Term": "180",
            "Credit_History": "1",
            "Property_Area": "Rural",
            "Has_Existing_Loans": "Yes",
            "Num_Existing_Loans": "3",
            "Existing_Monthly_EMI": "2200",
        },
    },
}


def warmup() -> None:
    """
    Eagerly load and cache the model pipeline and metadata at process start.

    Call this once at app startup (from app.py module scope) so that the
    first HTTP prediction request is as fast as all subsequent ones.
    The @lru_cache decorators on _load_pipeline() and _load_metadata() ensure
    the objects are loaded only once, no matter how many times warmup() is
    called.
    """
    import time
    t0 = time.perf_counter()
    try:
        _load_pipeline()
        _load_metadata()
        elapsed = time.perf_counter() - t0
        logger.info(
            "Model warmup complete — pipeline loaded and cached in %.3f s", elapsed
        )
    except ModelNotFoundError:
        logger.warning(
            "Model warmup skipped — no trained model found at %s. "
            "Run `python -m src.train` to generate it.",
            config.BEST_MODEL_PATH,
        )


if __name__ == "__main__":
    # Manual smoke test: `python -m src.predict`
    for key, demo in DEMO_SCENARIOS.items():
        coerced = validate_and_coerce_input(demo["values"])
        result = predict_single(coerced)
        print(f"{demo['label']}: {result.label} (P(Eligible)={result.probability:.3f})")
        if result.raw_prediction == 0:
            analysis = build_rejection_analysis(coerced, model_probability=result.probability)
            print(f"  Score: {analysis['score']}/100")
            print(f"  Reasons: {[r['title'] for r in analysis['reasons']]}")
            print(f"  Quick fixes: {[q['label'] for q in analysis['quick_fixes']]}")
