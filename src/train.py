"""
src/train.py

Leakage-free credit risk training pipeline:

    python -m src.train

Protocol:
1. Loads and deterministically cleans the dataset (supports large real-world CSVs via
   LOAN_DATA_PATH or default data/raw/loan_prediction.csv).
2. Generates EDA figures in reports/figures/.
3. Splits into training (80%) and strictly held-out test (20%) sets stratified by target
   with fixed random_state=42.
4. For each of 7 candidate models (LogisticRegression, DecisionTree, RandomForest, KNN,
   GradientBoosting, HistGradientBoosting, LightGBM):
   a. Wraps ColumnTransformer/Pipeline(preprocessor, estimator).
   b. Runs RandomizedSearchCV with 5-fold StratifiedKFold on X_train only.
   c. Computes out-of-fold CV metrics including ROC-AUC, PR-AUC (Eligible & Default class 0),
      default-class precision/recall, F1, and Brier score.
5. Selects the winning model strictly on training CV (ROC-AUC + class-0 recall gate).
6. Applies probability calibration (CalibratedClassifierCV) on X_train and evaluates
   calibration quality (Brier score + reliability diagram).
7. Selects the cost-optimal classification threshold on calibrated training OOF
   probabilities using configurable misclassification costs.
8. Evaluates once on the held-out test split, computes group fairness metrics by Gender
   and Marital Status saved to reports/, and saves SHAP artifacts for result-page XAI.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
import warnings
from functools import reduce
import operator

# Prevent Loky / Matplotlib sandbox subprocess warnings on Windows
os.environ["LOKY_MAX_CPU_COUNT"] = "1"
os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import resample

from src import config
from src.data_preprocessing import (
    build_preprocessor,
    get_missing_value_summary,
    get_transformed_feature_names,
    load_and_clean,
    load_raw_data,
    split_features_target,
)
from src.evaluate import (
    compute_fairness_metrics,
    compute_metrics,
    plot_calibration_and_cost,
    plot_confusion_matrix,
    plot_model_comparison,
    print_classification_report,
    save_fairness_reports,
    select_cost_optimal_threshold,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Minimum class-0 (Not Eligible / Default) OOF CV recall required to qualify as winner.
MIN_CLASS0_RECALL: float = 0.25

# Candidate model definitions and RandomizedSearchCV hyperparameter distributions
CANDIDATE_CONFIGS = [
    (
        "LogisticRegression",
        LogisticRegression(max_iter=2000, random_state=config.RANDOM_STATE),
        {
            "model__C":            [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
            "model__penalty":      ["l2"],
            "model__solver":       ["lbfgs", "liblinear"],
            "model__class_weight": [None, "balanced"],
        },
    ),
    (
        "DecisionTree",
        DecisionTreeClassifier(random_state=config.RANDOM_STATE),
        {
            "model__max_depth":         [2, 3, 4, 5, 6, 8],
            "model__min_samples_split": [2, 5, 10, 20],
            "model__min_samples_leaf":  [1, 3, 5, 10],
            "model__class_weight":      [None, "balanced"],
        },
    ),
    (
        "RandomForest",
        RandomForestClassifier(random_state=config.RANDOM_STATE, n_jobs=1),
        {
            "model__n_estimators":      [100, 200, 300],
            "model__max_depth":         [4, 6, 8, 12, None],
            "model__min_samples_split": [2, 4, 8],
            "model__min_samples_leaf":  [1, 2, 4],
            "model__class_weight":      [None, "balanced", "balanced_subsample"],
        },
    ),
    (
        "KNN",
        KNeighborsClassifier(),
        {
            "model__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
            "model__weights":     ["uniform", "distance"],
            "model__metric":      ["euclidean", "manhattan"],
        },
    ),
    (
        "GradientBoosting",
        GradientBoostingClassifier(random_state=config.RANDOM_STATE),
        {
            "model__n_estimators":  [50, 100, 150, 200],
            "model__learning_rate": [0.02, 0.03, 0.05, 0.1],
            "model__max_depth":     [2, 3, 4],
            "model__subsample":     [0.7, 0.85, 1.0],
        },
    ),
    (
        "HistGradientBoosting",
        HistGradientBoostingClassifier(random_state=config.RANDOM_STATE),
        {
            "model__max_iter":          [100, 200, 300],
            "model__learning_rate":     [0.02, 0.05, 0.1, 0.15],
            "model__max_leaf_nodes":    [15, 31, 63],
            "model__min_samples_leaf":  [10, 20, 35],
            "model__l2_regularization": [0.0, 0.1, 1.0],
        },
    ),
    (
        "LightGBM",
        LGBMClassifier(
            random_state=config.RANDOM_STATE,
            n_jobs=1,
            verbose=-1,
            force_col_wise=True,
        ),
        {
            "model__n_estimators":     [100, 200, 300],
            "model__learning_rate":    [0.02, 0.05, 0.1],
            "model__num_leaves":       [15, 31, 63],
            "model__max_depth":        [-1, 4, 6, 8],
            "model__min_child_samples": [10, 20, 35],
            "model__subsample":        [0.8, 1.0],
            "model__colsample_bytree": [0.8, 1.0],
            "model__class_weight":     [None, "balanced"],
        },
    ),
]


def run_eda(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> None:
    """Generate and save the required EDA figures from the dataset."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Target class distribution
    fig, ax = plt.subplots(figsize=(5, 4))
    cleaned_df[config.TARGET_COLUMN].replace(config.TARGET_DISPLAY_NAMES).value_counts().plot(
        kind="bar", color=["#2e7d32", "#c62828"], ax=ax
    )
    ax.set_title("Target Class Distribution (Loan_Status)")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of Applicants")
    plt.xticks(rotation=0)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "01_target_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Missing-value summary (raw data)
    missing = get_missing_value_summary(raw_df)
    missing = missing[missing > 0]
    fig, ax = plt.subplots(figsize=(6, 4))
    if not missing.empty:
        pd.Series(missing).plot(kind="barh", color="#ef6c00", ax=ax)
    else:
        ax.text(0.5, 0.5, "No Missing Values", ha="center", va="center")
    ax.set_title("Missing Values per Column (Raw Data)")
    ax.set_xlabel("Number of Missing Values")
    ax.set_ylabel("Column")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "02_missing_values.png", dpi=150)
    plt.close(fig)

    # 3. Numeric feature distributions
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, col in zip(axes.flatten(), config.NUMERIC_FEATURES):
        col_series = pd.Series(cleaned_df[col].dropna())
        sns.histplot(x=col_series.tolist(), kde=True, ax=ax, color="#1565c0")
        ax.set_title(col)
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
    for ax in axes.flatten()[len(config.NUMERIC_FEATURES):]:
        ax.axis("off")
    fig.suptitle("Numeric Feature Distributions", y=1.02)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "03_numeric_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Categorical feature counts vs Loan_Status
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes_flat = axes.flatten()
    plot_df = cleaned_df.copy()
    plot_df["Loan_Status_Label"] = plot_df[config.TARGET_COLUMN].replace(config.TARGET_DISPLAY_NAMES)
    for i, col in enumerate(config.CATEGORICAL_FEATURES):
        ax = axes_flat[i]
        sns.countplot(data=plot_df, x=col, hue="Loan_Status_Label", ax=ax, palette=["#2e7d32", "#c62828"])
        ax.set_title(f"{col} vs Loan Status")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.legend(title=None, fontsize=8)
        ax.tick_params(axis="x", rotation=15)
    fig.suptitle("Categorical Features vs Loan Status", y=1.01)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "04_categorical_vs_target.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. Correlation heatmap for numeric columns (+ binary target)
    corr_cols = config.NUMERIC_FEATURES + [config.TARGET_COLUMN]
    corr = cleaned_df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Heatmap — Numeric Features & Target")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "05_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 6. Loan amount vs applicant income
    sample_eda = (
        cleaned_df.sample(n=min(len(cleaned_df), 5000), random_state=config.RANDOM_STATE)
        if len(cleaned_df) > 5000 else cleaned_df
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.scatterplot(
        data=sample_eda, x="ApplicantIncome", y="LoanAmount",
        hue=sample_eda[config.TARGET_COLUMN].replace(config.TARGET_DISPLAY_NAMES),
        alpha=0.7, ax=ax, palette=["#2e7d32", "#c62828"]
    )
    ax.set_title("Applicant Income vs Loan Amount")
    ax.set_xlabel("Applicant Income (₹)")
    ax.set_ylabel("Loan Amount (thousands)")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "06_income_vs_loanamount.png", dpi=150)
    plt.close(fig)

    logger.info("Saved 6 EDA figures to %s", config.FIGURES_DIR)


def _total_grid_size(param_distributions: dict) -> int:
    sizes = [len(v) for v in param_distributions.values() if hasattr(v, "__len__")]
    return reduce(operator.mul, sizes, 1) if sizes else config.RANDOMIZED_SEARCH_N_ITER


def tune_and_cv(
    name: str,
    estimator,
    param_distributions: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    skf: StratifiedKFold,
) -> tuple:
    """
    Tune hyperparameters on X_train via RandomizedSearchCV (stratified CV,
    scoring='roc_auc', fixed random_state). Compute strictly out-of-fold CV
    metrics across X_train. The held-out test set is NEVER accessed here.
    """
    preprocessor = build_preprocessor()
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])

    n_iter = min(config.RANDOMIZED_SEARCH_N_ITER, _total_grid_size(param_distributions))

    rs = RandomizedSearchCV(
        pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        cv=skf,
        scoring="roc_auc",
        random_state=config.RANDOM_STATE,
        n_jobs=1,
        refit=True,
        verbose=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        rs.fit(X_train, y_train)

    best_pipeline = rs.best_estimator_

    # Out-of-fold CV predictions & probabilities strictly on X_train
    oof_pred = cross_val_predict(best_pipeline, X_train, y_train, cv=skf, method="predict")
    if hasattr(best_pipeline, "predict_proba"):
        oof_proba = cross_val_predict(best_pipeline, X_train, y_train, cv=skf, method="predict_proba")[:, 1]
        oof_roc = float(roc_auc_score(y_train, oof_proba))
        oof_pr = float(average_precision_score(y_train, oof_proba))
        oof_pr_default = float(average_precision_score(1 - y_train, 1.0 - oof_proba))
        oof_brier = float(brier_score_loss(y_train, oof_proba))
    else:
        oof_proba = None
        oof_roc = float("nan")
        oof_pr = float("nan")
        oof_pr_default = float("nan")
        oof_brier = float("nan")

    # Compute exact per-fold F1 mean & std over the stratified validation splits
    fold_f1s = []
    y_train_arr = np.asarray(y_train)
    for _, val_idx in skf.split(X_train, y_train):
        fold_f1s.append(float(f1_score(y_train_arr[val_idx], oof_pred[val_idx], zero_division=0)))
    cv_f1_mean = float(np.mean(fold_f1s))
    cv_f1_std = float(np.std(fold_f1s))

    oof_acc = float(accuracy_score(y_train, oof_pred))
    oof_f1 = float(f1_score(y_train, oof_pred, zero_division=0))
    oof_prec1 = float(precision_score(y_train, oof_pred, pos_label=1, zero_division=0))
    oof_rec1 = float(recall_score(y_train, oof_pred, pos_label=1, zero_division=0))
    oof_prec0 = float(precision_score(y_train, oof_pred, pos_label=0, zero_division=0))
    oof_rec0 = float(recall_score(y_train, oof_pred, pos_label=0, zero_division=0))

    best_params_clean = {k.replace("model__", ""): v for k, v in rs.best_params_.items()}
    logger.info(
        "  ✓ %-20s | ROC-AUC=%.4f | PR-AUC(Def)=%.4f | Def Rec=%.3f Prec=%.3f | CV F1=%.4f±%.4f",
        name, oof_roc, oof_pr_default, oof_rec0, oof_prec0, cv_f1_mean, cv_f1_std,
    )

    cv_metrics = {
        "cv_f1_mean": cv_f1_mean,
        "cv_f1_std": cv_f1_std,
        "cv_accuracy_oof": oof_acc,
        "cv_f1_oof": oof_f1,
        "cv_precision_oof": oof_prec1,
        "cv_recall_1_oof": oof_rec1,
        "cv_precision_0_oof": oof_prec0,
        "cv_recall_0_oof": oof_rec0,
        "cv_roc_auc_oof": oof_roc,
        "cv_pr_auc_oof": oof_pr,
        "cv_pr_auc_default_oof": oof_pr_default,
        "cv_brier_oof": oof_brier,
        "cv_search_roc_auc": float(rs.best_score_),
        "n_search_iter": n_iter,
        "best_params": best_params_clean,
    }
    return best_pipeline, cv_metrics, oof_proba


def main() -> None:
    start_time = time.time()
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 1. Load dataset ----------------------------------------------------
    raw_df = load_raw_data()
    cleaned_df = load_and_clean()
    class_dist = cleaned_df[config.TARGET_COLUMN].value_counts(normalize=True).round(4).to_dict()
    logger.info("Dataset shape: %d rows, %d columns", *cleaned_df.shape)
    logger.info("Class distribution: %s", class_dist)

    # ---- 2. EDA -------------------------------------------------------------
    run_eda(raw_df, cleaned_df)

    # ---- 3. Leak-free Train/Test Split (80:20, stratified) -----------------
    X, y = split_features_target(cleaned_df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )
    logger.info(
        "Train set: %d rows (eligible=%d, default=%d)",
        len(X_train), int(y_train.sum()), int((y_train == 0).sum()),
    )
    logger.info(
        "Held-out test set: %d rows (eligible=%d, default=%d)",
        len(X_test), int(y_test.sum()), int((y_test == 0).sum()),
    )

    # ---- 4. Stratified RandomizedSearchCV on X_train ONLY ------------------
    skf = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    cv_records = {}
    fitted_pipelines = {}
    oof_probabilities = {}

    logger.info("=== STEP 1: Stratified RandomizedSearchCV across 7 Candidate Models ===")
    for name, estimator, param_dist in CANDIDATE_CONFIGS:
        logger.info("Tuning candidate: %s", name)
        pipe, cv_metrics, oof_proba = tune_and_cv(name, estimator, param_dist, X_train, y_train, skf)
        fitted_pipelines[name] = pipe
        cv_records[name] = cv_metrics
        oof_probabilities[name] = oof_proba

    cv_rows = []
    for name, m in cv_records.items():
        cv_rows.append({
            "model": name,
            "cv_roc_auc_oof": m["cv_roc_auc_oof"],
            "cv_pr_auc_default_oof": m["cv_pr_auc_default_oof"],
            "cv_pr_auc_oof": m["cv_pr_auc_oof"],
            "cv_recall_0_oof": m["cv_recall_0_oof"],
            "cv_precision_0_oof": m["cv_precision_0_oof"],
            "cv_f1_mean": m["cv_f1_mean"],
            "cv_f1_std": m["cv_f1_std"],
            "cv_accuracy_oof": m["cv_accuracy_oof"],
            "cv_brier_oof": m["cv_brier_oof"],
        })
    cv_ranking_df = pd.DataFrame(cv_rows).sort_values(
        by=["cv_roc_auc_oof", "cv_pr_auc_default_oof"], ascending=False
    )
    logger.info("\nTraining CV Ranking (by ROC-AUC & Default PR-AUC):\n%s", cv_ranking_df.to_string(index=False))

    # ---- 5. Model Selection strictly on Training CV ------------------------
    eligible_df = cv_ranking_df[cv_ranking_df["cv_recall_0_oof"] >= MIN_CLASS0_RECALL]
    if eligible_df.empty:
        logger.warning("All models failed class-0 recall gate; selecting top CV ROC-AUC model.")
        best_name = str(cv_ranking_df.iloc[0]["model"])
    else:
        best_name = str(eligible_df.iloc[0]["model"])

    best_base_pipeline = fitted_pipelines[best_name]
    best_cv_stats = cv_records[best_name]
    logger.info(
        ">>> Selected Base Model (Training CV): %s (ROC-AUC=%.4f, Default PR-AUC=%.4f, Def Recall=%.3f)",
        best_name,
        best_cv_stats["cv_roc_auc_oof"],
        best_cv_stats["cv_pr_auc_default_oof"],
        best_cv_stats["cv_recall_0_oof"],
    )

    # ---- 6. Probability Calibration on X_train ONLY -------------------------
    logger.info("=== STEP 2: Probability Calibration (%s) on Training Split ===", config.CALIBRATION_METHOD)
    cal_inner_cv = StratifiedKFold(
        n_splits=config.CALIBRATION_CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )
    cal_eval_estimator = CalibratedClassifierCV(
        estimator=clone(best_base_pipeline),
        method=config.CALIBRATION_METHOD,
        cv=cal_inner_cv,
    )
    oof_proba_uncal = oof_probabilities[best_name]
    oof_proba_cal = cross_val_predict(
        cal_eval_estimator, X_train, y_train, cv=skf, method="predict_proba"
    )[:, 1]

    brier_uncal_oof = float(brier_score_loss(y_train, oof_proba_uncal))
    brier_cal_oof = float(brier_score_loss(y_train, oof_proba_cal))
    roc_cal_oof = float(roc_auc_score(y_train, oof_proba_cal))
    pr_def_cal_oof = float(average_precision_score(1 - y_train, 1.0 - oof_proba_cal))
    logger.info(
        "Calibration OOF: Brier %.4f -> %.4f | ROC-AUC=%.4f | Default PR-AUC=%.4f",
        brier_uncal_oof, brier_cal_oof, roc_cal_oof, pr_def_cal_oof,
    )

    # Fit final calibrated model on full X_train
    calibrated_model = CalibratedClassifierCV(
        estimator=clone(best_base_pipeline),
        method=config.CALIBRATION_METHOD,
        cv=StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE),
    )
    calibrated_model.fit(X_train, y_train)

    # ---- 7. Cost-Based Threshold Selection on Calibrated Training OOF ------
    logger.info("=== STEP 3: Cost-Based Threshold Selection ===")
    cost_result = select_cost_optimal_threshold(
        y_true=y_train,
        y_proba=oof_proba_cal,
        cost_false_approval=config.COST_FALSE_APPROVAL,
        cost_false_rejection=config.COST_FALSE_REJECTION,
    )
    optimal_threshold = float(cost_result["optimal_threshold"])

    # Compute OOF F1 mean/std for the calibrated model at the selected cost-optimal threshold
    oof_pred_cal_opt = (oof_proba_cal >= optimal_threshold).astype(int)
    y_train_arr = np.asarray(y_train)
    cal_fold_f1s = [
        float(f1_score(y_train_arr[val_idx], oof_pred_cal_opt[val_idx], zero_division=0))
        for _, val_idx in skf.split(X_train, y_train)
    ]
    cal_cv_f1_mean = float(np.mean(cal_fold_f1s))
    cal_cv_f1_std = float(np.std(cal_fold_f1s))

    plot_calibration_and_cost(
        y_train_oof=y_train,
        proba_uncal_oof=oof_proba_uncal,
        proba_cal_oof=oof_proba_cal,
        cost_result=cost_result,
        cal_fig_path=config.FIGURES_DIR / "10_calibration_curve.png",
        cost_fig_path=config.FIGURES_DIR / "11_cost_threshold_curve.png",
    )

    # ---- 8. Evaluate Once on Held-Out Test Set -----------------------------
    logger.info("=== STEP 4: Final Evaluation on Held-Out Test Set (N=%d) ===", len(X_test))
    test_rows = []
    reports_text = {}

    for name, pipe in fitted_pipelines.items():
        if name == best_name:
            y_proba = calibrated_model.predict_proba(X_test)[:, 1]
            y_pred = (y_proba >= optimal_threshold).astype(int)
            eval_label = f"{name} (Calibrated @ t={optimal_threshold:.2f})"
            cv_f1_m, cv_f1_s = cal_cv_f1_mean, cal_cv_f1_std
        else:
            y_proba = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else None
            y_pred = pipe.predict(X_test)
            eval_label = name
            cv_f1_m, cv_f1_s = cv_records[name]["cv_f1_mean"], cv_records[name]["cv_f1_std"]

        metrics = compute_metrics(y_test, y_pred, y_proba)
        reports_text[eval_label] = print_classification_report(y_test, y_pred, eval_label)

        cm_path = config.FIGURES_DIR / f"confusion_matrix_{name}.png"
        plot_confusion_matrix(y_test, y_pred, eval_label, cm_path)

        cv_m = cv_records[name]
        test_rows.append({
            "model": name,
            "cv_f1_mean": round(cv_f1_m, 4),
            "cv_f1_std": round(cv_f1_s, 4),
            "cv_accuracy_oof": round(cv_m["cv_accuracy_oof"], 4),
            "cv_recall_0_oof": round(cv_m["cv_recall_0_oof"], 4),
            "cv_precision_0_oof": round(cv_m["cv_precision_0_oof"], 4),
            "cv_recall_1_oof": round(cv_m["cv_recall_1_oof"], 4),
            "cv_roc_auc_oof": round(cv_m["cv_roc_auc_oof"], 4),
            "cv_pr_auc_oof": round(cv_m["cv_pr_auc_oof"], 4),
            "cv_pr_auc_default_oof": round(cv_m["cv_pr_auc_default_oof"], 4),
            "accuracy": round(metrics["accuracy"], 4),
            "balanced_accuracy": round(metrics["balanced_accuracy"], 4),
            "precision": round(metrics["precision"], 4),
            "recall": round(metrics["recall"], 4),
            "f1_score": round(metrics["f1_score"], 4),
            "macro_f1": round(metrics["macro_f1"], 4),
            "roc_auc": round(metrics["roc_auc"], 4) if not np.isnan(metrics["roc_auc"]) else None,
            "pr_auc": round(metrics["pr_auc"], 4) if not np.isnan(metrics["pr_auc"]) else None,
            "pr_auc_default": round(metrics["pr_auc_default"], 4) if not np.isnan(metrics["pr_auc_default"]) else None,
            "brier_score": round(metrics["brier_score"], 4) if not np.isnan(metrics["brier_score"]) else None,
            "expected_cost": round(metrics["expected_cost"], 4),
            "recall_class_0": round(metrics["recall_class_0"], 4),
            "recall_class_1": round(metrics["recall_class_1"], 4),
            "precision_class_0": round(metrics["precision_class_0"], 4),
            "precision_class_1": round(metrics["precision_class_1"], 4),
            "tn": metrics["tn"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
            "tp": metrics["tp"],
        })

    comparison_df = pd.DataFrame(test_rows).sort_values(
        by=["cv_roc_auc_oof", "cv_pr_auc_default_oof"], ascending=False
    )
    comparison_df.to_csv(config.MODEL_COMPARISON_CSV, index=False)
    logger.info("Saved comparison CSV -> %s", config.MODEL_COMPARISON_CSV)

    with open(config.METRICS_DIR / "classification_reports.txt", "w", encoding="utf-8") as f:
        for label, rep in reports_text.items():
            f.write(f"=== {label} ===\n{rep}\n\n")

    plot_model_comparison(comparison_df, config.FIGURES_DIR / "07_model_comparison.png")

    # ---- 9. Fairness Audit by Gender and Marital Status --------------------
    logger.info("=== STEP 5: Fairness Metrics by Gender & Marital Status ===")
    final_y_proba = calibrated_model.predict_proba(X_test)[:, 1]
    final_y_pred = (final_y_proba >= optimal_threshold).astype(int)
    fairness_result = compute_fairness_metrics(
        X_test, y_test, final_y_pred, final_y_proba, sensitive_columns=config.FAIRNESS_ATTRIBUTES
    )
    save_fairness_reports(
        fairness_result,
        csv_path=config.FAIRNESS_CSV,
        json_path=config.FAIRNESS_JSON,
        fig_path=config.FIGURES_DIR / "09_fairness_by_group.png",
    )

    # ---- 10. Save Calibrated Pipeline, SHA-256 Digest, SHAP Artifacts & Metadata ---
    joblib.dump(calibrated_model, config.BEST_MODEL_PATH)
    sha256_hash = hashlib.sha256()
    with open(config.BEST_MODEL_PATH, "rb") as mf:
        for chunk in iter(lambda: mf.read(65536), b""):
            sha256_hash.update(chunk)
    model_sha256 = sha256_hash.hexdigest()
    with open(config.BEST_MODEL_SHA256_PATH, "w", encoding="utf-8") as sf:
        sf.write(f"{model_sha256}  {config.BEST_MODEL_PATH.name}\n")
    logger.info("Saved calibrated best pipeline -> %s (sha256=%s)", config.BEST_MODEL_PATH, model_sha256)

    # Save SHAP artifacts using the fitted base pipeline on X_train
    preprocessor_fitted = best_base_pipeline.named_steps["preprocessor"]
    X_train_transformed = preprocessor_fitted.transform(X_train)
    bg_size = min(config.SHAP_BACKGROUND_SIZE, len(X_train_transformed))
    bg_sample = resample(
        X_train_transformed,
        n_samples=bg_size,
        replace=False,
        random_state=config.RANDOM_STATE,
    )
    shap_bundle = {
        "base_pipeline": best_base_pipeline,
        "background_X": np.asarray(bg_sample, dtype=float),
        "feature_names": get_transformed_feature_names(preprocessor_fitted),
        "model_name": best_name,
    }
    joblib.dump(shap_bundle, config.SHAP_ARTIFACTS_PATH)
    logger.info("Saved SHAP artifacts (%d background samples) -> %s", bg_size, config.SHAP_ARTIFACTS_PATH)

    best_test_row = [r for r in test_rows if r["model"] == best_name][0]
    metadata = {
        "best_model_name": best_name,
        "selection_protocol": (
            "5-Fold Stratified RandomizedSearchCV on X_train (scored by ROC-AUC, "
            "selected by CV ROC-AUC & Default PR-AUC with recall_class_0 >= 0.25 gate)"
        ),
        "calibration": {
            "method": config.CALIBRATION_METHOD,
            "cv_folds": config.CV_FOLDS,
            "oof_brier_before": round(brier_uncal_oof, 4),
            "oof_brier_after": round(brier_cal_oof, 4),
            "oof_roc_auc_calibrated": round(roc_cal_oof, 4),
            "oof_pr_auc_default_calibrated": round(pr_def_cal_oof, 4),
        },
        "cost_threshold_selection": {
            "method": "expected_cost_minimization_calibrated_oof",
            "cost_false_approval": cost_result["cost_false_approval"],
            "cost_false_rejection": cost_result["cost_false_rejection"],
            "optimal_threshold": optimal_threshold,
            "min_expected_cost_oof": round(cost_result["min_expected_cost"], 4),
            "expected_cost_at_050_oof": round(cost_result["cost_at_050"], 4),
        },
        "prediction_scope": {
            "dataset_path": str(config.RAW_DATA_PATH),
            "total_records": len(cleaned_df),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "positive_class_pct_train": round(float(y_train.mean()) * 100, 2),
            "negative_class_pct_train": round(float((y_train == 0).mean()) * 100, 2),
        },
        "optimal_threshold": optimal_threshold,
        "cv_metrics_train": {
            "cv_f1_mean": round(cal_cv_f1_mean, 4),
            "cv_f1_std": round(cal_cv_f1_std, 4),
            "cv_accuracy_oof": round(best_cv_stats["cv_accuracy_oof"], 4),
            "cv_recall_0_oof": round(best_cv_stats["cv_recall_0_oof"], 4),
            "cv_precision_0_oof": round(best_cv_stats["cv_precision_0_oof"], 4),
            "cv_recall_1_oof": round(best_cv_stats["cv_recall_1_oof"], 4),
            "cv_roc_auc_oof": round(best_cv_stats["cv_roc_auc_oof"], 4),
            "cv_pr_auc_oof": round(best_cv_stats["cv_pr_auc_oof"], 4),
            "cv_pr_auc_default_oof": round(best_cv_stats["cv_pr_auc_default_oof"], 4),
            "cv_brier_oof": round(best_cv_stats["cv_brier_oof"], 4),
        },
        "test_metrics_raw": {
            "accuracy": best_test_row["accuracy"],
            "balanced_accuracy": best_test_row["balanced_accuracy"],
            "precision": best_test_row["precision"],
            "recall": best_test_row["recall"],
            "f1_score": best_test_row["f1_score"],
            "macro_f1": best_test_row["macro_f1"],
            "roc_auc": best_test_row["roc_auc"],
            "pr_auc": best_test_row["pr_auc"],
            "pr_auc_default": best_test_row["pr_auc_default"],
            "brier_score": best_test_row["brier_score"],
            "expected_cost": best_test_row["expected_cost"],
            "recall_class_0": best_test_row["recall_class_0"],
            "recall_class_1": best_test_row["recall_class_1"],
            "precision_class_0": best_test_row["precision_class_0"],
            "precision_class_1": best_test_row["precision_class_1"],
            "confusion_matrix": {
                "tn": best_test_row["tn"],
                "fp": best_test_row["fp"],
                "fn": best_test_row["fn"],
                "tp": best_test_row["tp"],
            },
        },
        "fairness_summary": fairness_result["summary"],
        "fairness_reports": {
            "csv": str(config.FAIRNESS_CSV),
            "json": str(config.FAIRNESS_JSON),
        },
        "feature_columns": config.FEATURE_COLUMNS,
        "best_hyperparameters": {
            k: (v.item() if hasattr(v, "item") else v)
            for k, v in best_cv_stats["best_params"].items()
        },
        "random_state": config.RANDOM_STATE,
        "test_size": config.TEST_SIZE,
        "model_sha256": model_sha256,
        "trained_at_unix": time.time(),
    }

    with open(config.BEST_MODEL_META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Saved metadata -> %s", config.BEST_MODEL_META_PATH)

    plot_confusion_matrix(
        y_test,
        final_y_pred,
        f"Best Calibrated Model — {best_name} (t={optimal_threshold:.2f}, Acc={best_test_row['accuracy']*100:.1f}%)",
        config.FIGURES_DIR / "08_best_model_confusion_matrix.png",
    )

    # ---- 11. Concise Measured Summary --------------------------------------
    elapsed = time.time() - start_time
    print("\n" + "=" * 100)
    print("LOAN APPROVAL / CREDIT RISK TRAINING COMPLETE")
    print("=" * 100)
    print(f"Dataset: {config.RAW_DATA_PATH} (N={len(cleaned_df)}, Train={len(X_train)}, Test={len(X_test)})")
    print(f"Calibration: {config.CALIBRATION_METHOD} (OOF Brier: {brier_uncal_oof:.4f} -> {brier_cal_oof:.4f})")
    print(
        f"Cost-Based Threshold: {optimal_threshold:.2f} "
        f"(FP cost={config.COST_FALSE_APPROVAL:.1f}, FN cost={config.COST_FALSE_REJECTION:.1f}, "
        f"OOF Cost={cost_result['min_expected_cost']:.4f} vs {cost_result['cost_at_050']:.4f} @ 0.50)"
    )
    print("-" * 100)
    cols_print = [
        "model", "cv_roc_auc_oof", "cv_pr_auc_default_oof",
        "roc_auc", "pr_auc_default", "recall_class_0", "precision_class_0",
        "accuracy", "f1_score", "expected_cost",
    ]
    print(comparison_df[cols_print].to_string(index=False))
    print("-" * 100)
    print(f"Winner: {best_name} (Calibrated @ threshold={optimal_threshold:.2f})")
    print(
        f"  Test ROC-AUC={best_test_row['roc_auc']} | Default PR-AUC={best_test_row['pr_auc_default']} | "
        f"Default Recall={best_test_row['recall_class_0']} | Default Precision={best_test_row['precision_class_0']}"
    )
    print(f"  Test Accuracy={best_test_row['accuracy']} | F1={best_test_row['f1_score']} | Expected Cost={best_test_row['expected_cost']}")
    for attr, f_sum in fairness_result["summary"].items():
        print(
            f"  Fairness ({attr}): DPD={f_sum['demographic_parity_difference']:.4f}, "
            f"DI Ratio={f_sum['disparate_impact_ratio']:.4f}, "
            f"EOD={f_sum['equal_opportunity_difference']:.4f}"
        )
    print("=" * 100)
    print(f"Artifacts: {config.BEST_MODEL_PATH}, {config.SHAP_ARTIFACTS_PATH}, {config.FAIRNESS_CSV}")
    print(f"Total time: {elapsed:.1f} s")
    print("=" * 100 + "\n")


if __name__ == "__main__":
    main()
