"""
src/finance.py

Standard amortizing loan EMI and household affordability helpers.
Used consistently by server-side underwriting rules (src/predict.py) and
UI rendering (app.py / templates/result.html).

Note: The scikit-learn pipeline's internal FeatureEngineer keeps its exact
training-time ratio definition inside src/data_preprocessing.py so there is no
training/serving skew.
"""

from __future__ import annotations

from typing import Dict

from src import config


def emi(principal: float, annual_rate_pct: float, months: float) -> float:
    """Compute monthly amortizing EMI given principal, annual rate (%), and term in months."""
    if principal <= 0 or months <= 0:
        return 0.0
    r = annual_rate_pct / 12.0 / 100.0
    if r == 0:
        return principal / months
    factor = (1.0 + r) ** months
    return principal * r * factor / (factor - 1.0)


def principal_for_emi(target_emi: float, annual_rate_pct: float, months: float) -> float:
    """Inverse EMI formula: maximum principal affordable for a target monthly EMI."""
    if target_emi <= 0 or months <= 0:
        return 0.0
    r = annual_rate_pct / 12.0 / 100.0
    if r == 0:
        return target_emi * months
    factor = (1.0 + r) ** months
    return target_emi * (factor - 1.0) / (r * factor)


def get_assumed_annual_rate(loan_type: str = "Home Loan") -> float:
    """Return the configured midpoint annual interest rate (%) for *loan_type*."""
    cfg = config.LOAN_TYPE_CONFIG.get(loan_type, config.LOAN_TYPE_CONFIG["Home Loan"])
    return float(cfg.get("assumed_annual_rate", config.DEFAULT_ASSUMED_ANNUAL_RATE))


def compute_affordability(
    applicant_income: float,
    coapplicant_income: float,
    loan_amount: float,
    loan_term: float,
    existing_emi: float,
    loan_type: str = "Home Loan",
) -> Dict[str, float]:
    """Compute interest-bearing new EMI, total monthly debt, DTI %, and net disposable income."""
    assumed_rate = get_assumed_annual_rate(loan_type)
    type_cfg = config.LOAN_TYPE_CONFIG.get(loan_type, config.LOAN_TYPE_CONFIG["Home Loan"])
    max_dti = float(type_cfg.get("max_dti", config.MAX_TOTAL_DTI))

    total_income = float(applicant_income) + float(coapplicant_income)
    new_emi = emi(float(loan_amount), assumed_rate, float(loan_term))
    total_debt = new_emi + float(existing_emi)
    net_disposable = total_income - total_debt
    total_dti = (total_debt / total_income * 100.0) if total_income > 0 else 999.0
    new_dti = (new_emi / total_income * 100.0) if total_income > 0 else 999.0

    return {
        "assumed_rate": assumed_rate,
        "max_dti": max_dti,
        "total_income": total_income,
        "new_emi": new_emi,
        "existing_emi": float(existing_emi),
        "total_debt": total_debt,
        "net_disposable": net_disposable,
        "total_dti": total_dti,
        "new_dti": new_dti,
    }
