"""
src/data_preprocessing.py

Loading, cleaning, and preprocessing utilities for the Loan Approval
Prediction System.

Why preprocessing is needed
----------------------------
The raw dataset mixes numeric columns (income, loan amount, term, credit
history) with categorical columns (gender, marital status, education,
property area) and contains real missing values in several fields. Most
scikit-learn estimators cannot consume NaNs or strings directly, and
Logistic Regression / KNN are sensitive to feature scale (income is in the
thousands while credit history is 0/1). We therefore build a single
scikit-learn ``Pipeline`` + ``ColumnTransformer`` that:

1. Imputes missing numeric values with the median (robust to the skew in
   income and loan-amount columns).
2. Imputes missing categorical values with the most frequent category.
3. One-hot encodes categorical columns, with ``handle_unknown="ignore"`` so
   a category never seen during training (e.g. a new Property_Area value)
   does not crash the Flask app at inference time.
4. Scales numeric columns with ``StandardScaler`` for the two models that
   are sensitive to feature magnitude (Logistic Regression and KNN); the
   tree-based models ignore scaling but sharing one preprocessed matrix
   keeps the code simple and the app fast.

Fitting this pipeline only on the training split (never on test data) is
what prevents data leakage: the median/mode/scale statistics must come
only from data the model is "allowed" to have seen.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin

from src import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Derived numeric features engineered INSIDE the pipeline by FeatureEngineer.
# These are NOT part of config.FEATURE_COLUMNS (the form still only sends the
# 11 raw fields). They are computed from the raw fields and then passed
# through the same median-impute → StandardScaler branch as the raw numerics.
# --------------------------------------------------------------------------
DERIVED_NUMERIC_FEATURES = [
    "TotalIncome",               # ApplicantIncome + CoapplicantIncome
    "EMI_to_Income",             # (LoanAmount * 1000 / Term) / TotalIncome — DTI ratio
    "LoanToIncome",              # (LoanAmount * 1000) / (TotalIncome * 12) — LTI ratio
    "Log_ApplicantIncome",       # log1p(ApplicantIncome) — de-skews right-tailed distribution
    "Log_CoapplicantIncome",     # log1p(CoapplicantIncome)
    "Log_LoanAmount",            # log1p(LoanAmount)
    "IncomeByLoan",              # TotalIncome / LoanAmount — income-per-thousand-borrowed
    "Credit_History_Missing",    # indicator for missing credit history
    "Income_Per_Dependent",      # TotalIncome / (Dependents + 1)
    "Credit_x_TotalIncome",      # Credit_History * log1p(TotalIncome)
    "Credit_x_Semiurban",        # Credit_History * (Property_Area == 'Semiurban')
    "Credit_x_DTI",              # Credit_History / (DTI + 0.05)
    "High_DTI",                  # DTI > 0.40 flag
    "Has_Coapplicant",           # CoapplicantIncome > 0 flag
    "Semiurban",                 # Property_Area == 'Semiurban'
    "Rural",                     # Property_Area == 'Rural'
    "Married_and_Coapplicant",   # Married == 'Yes' and CoapplicantIncome > 0
]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Stateless sklearn transformer that engineers domain-specific derived
    features from the raw loan application fields.

    Why these features matter
    -------------------------
    In the raw dataset, ApplicantIncome has a correlation of only ~0.005
    with the approval target because repayability depends on the *ratio*
    of EMI-to-income, not the absolute income. Derived ratio/log features
    expose this relationship directly, giving the model much stronger signal
    and sharper probability estimates for clear-cut profiles.

    This transformer is inserted as the first step inside build_preprocessor()
    so that both training and inference automatically compute these features
    from the same 11 raw form fields — no changes needed in predict.py.
    """

    def fit(self, X, y=None):
        """Stateless: nothing to fit."""
        return self

    def transform(self, X, y=None):
        """Add derived columns to X and return the enriched DataFrame."""
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(
                X, columns=config.FEATURE_COLUMNS  # type: ignore[arg-type]
            )
        else:
            X = X.copy()

        # Fill NaN conservatively before computing ratios so the result is
        # numeric (not NaN). The median imputer that follows will replace any
        # remaining NaNs in the *original* columns consistently.
        applicant   = X["ApplicantIncome"].fillna(0)
        coapplicant = X["CoapplicantIncome"].fillna(0)
        loan_amount = X["LoanAmount"].fillna(128.0)
        loan_term   = X["Loan_Amount_Term"].fillna(360).clip(lower=1)
        credit_raw  = X["Credit_History"] if "Credit_History" in X.columns else pd.Series(1.0, index=X.index)
        credit_isna = credit_raw.isna().astype(float)
        credit      = credit_raw.fillna(1.0)

        dep_col = X["Dependents"] if "Dependents" in X.columns else pd.Series("0", index=X.index)
        dep_map = {"0": 0, "1": 1, "2": 2, "3+": 3, 0: 0, 1: 1, 2: 2, 3: 3}
        dep_num = dep_col.map(dep_map).fillna(0).astype(float)

        prop_col = X["Property_Area"] if "Property_Area" in X.columns else pd.Series("Urban", index=X.index)
        married_col = X["Married"] if "Married" in X.columns else pd.Series("No", index=X.index)

        total_income = applicant + coapplicant
        safe_income  = total_income.clip(lower=1)  # avoid divide-by-zero
        safe_loan    = loan_amount.clip(lower=1)
        monthly_emi  = (loan_amount * 1000.0) / loan_term

        dti = monthly_emi / safe_income
        lti = (loan_amount * 1000.0) / (safe_income * 12.0)

        X["TotalIncome"]             = total_income
        X["EMI_to_Income"]           = dti
        X["LoanToIncome"]            = lti
        X["Log_ApplicantIncome"]     = np.log1p(applicant)
        X["Log_CoapplicantIncome"]   = np.log1p(coapplicant)
        X["Log_LoanAmount"]          = np.log1p(loan_amount)
        X["IncomeByLoan"]            = safe_income / safe_loan
        X["Credit_History_Missing"]  = credit_isna
        X["Income_Per_Dependent"]    = total_income / (dep_num + 1.0)
        X["Credit_x_TotalIncome"]    = credit * np.log1p(total_income)
        X["Credit_x_Semiurban"]      = credit * (prop_col == "Semiurban").astype(float)
        X["Credit_x_DTI"]            = credit / (dti + 0.05)
        X["High_DTI"]                = (dti > 0.40).astype(float)
        X["Has_Coapplicant"]         = (coapplicant > 0).astype(float)
        X["Semiurban"]               = (prop_col == "Semiurban").astype(float)
        X["Rural"]                   = (prop_col == "Rural").astype(float)
        X["Married_and_Coapplicant"] = ((married_col == "Yes") & (coapplicant > 0)).astype(float)

        return X


def load_raw_data(path: Path = config.RAW_DATA_PATH) -> pd.DataFrame:
    """
    Load the authentic Kaggle / Analytics Vidhya loan dataset.
    The raw dataset has 614 rows representing historical home loan applications.
    No synthetic data or manufactured multi-loan outcomes are added.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "See data/README.md for download instructions."
        )

    df = pd.read_csv(path)
    logger.info("Loaded authentic loan dataset: %d rows, %d columns from %s", *df.shape, path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Deterministic, leakage-safe cleaning steps applied BEFORE the
    train/test split (these are structural fixes, not statistics learned
    from the data, so applying them pre-split is safe):

    - drop exact duplicate rows
    - drop the identifier column (Loan_ID) -> not a predictive feature
    - drop rows where the target itself is missing (can't train/evaluate
      on an unlabeled row)
    - robustly map the target to binary {0, 1}
    - normalise the '3+' dependents string is KEPT as a category (it is
      a legitimate categorical level, not a data-entry error)
    """
    n_before = len(df)
    df = df.drop_duplicates().copy()
    n_after_dedup = len(df)
    if n_before != n_after_dedup:
        logger.info("Removed %d duplicate rows", n_before - n_after_dedup)

    if config.ID_COLUMN in df.columns:
        df = df.drop(columns=[config.ID_COLUMN])

    # Robust target cleaning: strip whitespace/case, drop unlabeled rows,
    # then map to binary. Guards against stray values like ' Y', 'y', NaN.
    df[config.TARGET_COLUMN] = df[config.TARGET_COLUMN].astype(str).str.strip().str.upper()
    valid_mask = df[config.TARGET_COLUMN].isin(
        [config.TARGET_POSITIVE_LABEL, config.TARGET_NEGATIVE_LABEL]
    )
    n_dropped_target = (~valid_mask).sum()
    if n_dropped_target:
        logger.info("Dropping %d rows with missing/invalid target values", n_dropped_target)
    df = pd.DataFrame(df[valid_mask].copy())

    df[config.TARGET_COLUMN] = (
        df[config.TARGET_COLUMN] == config.TARGET_POSITIVE_LABEL
    ).astype(int)

    # Keep only the columns the model is actually allowed to use, plus the
    # target. This is also where target leakage is structurally prevented:
    # the raw dataset has no post-decision fields (e.g. disbursal date,
    # final EMI schedule) to begin with, and Loan_ID is already dropped
    # above, so FEATURE_COLUMNS + TARGET_COLUMN is a safe, minimal set.
    keep_cols = config.FEATURE_COLUMNS + [config.TARGET_COLUMN]
    missing_cols = [c for c in keep_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Expected columns missing from dataset: {missing_cols}")
    df = pd.DataFrame(df[keep_cols])

    logger.info(
        "Cleaned dataset: %d rows, %d columns (dropped %d duplicate + %d unlabeled rows)",
        len(df), df.shape[1], n_before - n_after_dedup, n_dropped_target,
    )
    return df.reset_index(drop=True)


def get_missing_value_summary(df: pd.DataFrame) -> pd.Series:
    """Return count of missing values per column, descending."""
    return df.isnull().sum().sort_values(ascending=False)


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned dataframe into X (features) and y (binary target)."""
    X = pd.DataFrame(df[config.FEATURE_COLUMNS].copy())
    y = df[config.TARGET_COLUMN].copy()
    assert isinstance(y, pd.Series)  # always true; helps type checker
    return X, y


def build_preprocessor() -> Pipeline:
    """
    Build and return a full sklearn preprocessing Pipeline that:

    1. **FeatureEngineer** — computes 7 derived numeric features from the raw
       11 fields (DTI ratio, LTI ratio, log-transforms, total income, etc.)
    2. **ColumnTransformer** — processes all numeric columns (original + derived)
       with median imputation + StandardScaler, and all categorical columns with
       mode imputation + OneHotEncoding.

    Fitting must happen only on the training split (done inside train.py) to
    prevent data leakage: the median/mode/scale statistics come only from
    training data.

    The returned Pipeline is used as the 'preprocessor' step in the outer
    training Pipeline(preprocessor, model), so the full data flow is:

        raw features → FeatureEngineer → imputation/scaling/encoding → model
    """
    all_numeric = config.NUMERIC_FEATURES + DERIVED_NUMERIC_FEATURES

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    column_transformer = ColumnTransformer(
        transformers=[
            ("numeric",     numeric_transformer,     all_numeric),
            ("categorical", categorical_transformer, config.CATEGORICAL_FEATURES),
        ],
        sparse_threshold=0.0,
    )

    # Wrap FeatureEngineer + ColumnTransformer in one Pipeline so the caller
    # (train.py) just does Pipeline([("preprocessor", build_preprocessor()),
    # ("model", estimator)]) without knowing the internal structure.
    return Pipeline(steps=[
        ("feature_engineer", FeatureEngineer()),
        ("column_transform", column_transformer),
    ])


def get_transformed_feature_names(preprocessor: Pipeline) -> list[str]:
    """Return clean feature names produced by the fitted preprocessor Pipeline."""
    col_tf = preprocessor.named_steps["column_transform"]
    raw_names = col_tf.get_feature_names_out()
    clean_names = []
    for name in raw_names:
        if "__" in name:
            clean_names.append(name.split("__", 1)[1])
        else:
            clean_names.append(str(name))
    return clean_names


def load_and_clean(path: Path = config.RAW_DATA_PATH) -> pd.DataFrame:
    """Convenience wrapper: load raw CSV then apply clean_data()."""
    return clean_data(load_raw_data(path))


if __name__ == "__main__":
    # Quick manual check: `python -m src.data_preprocessing`
    raw = load_raw_data()
    print("\nRaw shape:", raw.shape)
    print("\nMissing values (raw):\n", get_missing_value_summary(raw))
    cleaned = clean_data(raw)
    print("\nCleaned shape:", cleaned.shape)
    print("\nClass distribution:\n", cleaned[config.TARGET_COLUMN].value_counts(normalize=True))
