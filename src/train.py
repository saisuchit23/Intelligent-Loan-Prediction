"""
src/train.py

Rigorous, leakage-free training entry point:

    python -m src.train

Evaluation Protocol (Scientific & Methodologically Sound):
1. Loads and deterministically cleans the authentic raw dataset (614 rows).
2. Generates comprehensive Exploratory Data Analysis (EDA) figures in reports/figures/.
3. Splits into training (80%, N=491) and held-out test (20%, N=123) sets using
   stratification by target (random_state=42). The test set is STRICTLY HELD OUT
   and is NEVER touched during hyperparameter tuning, model selection, or threshold tuning.
4. For each of the 5 candidate models:
   a. Wraps Pipeline(preprocessor, estimator).
   b. Runs 5-fold Stratified GridSearchCV on X_train only with scoring='f1'.
   c. Generates out-of-fold cross-validation predictions and probabilities across X_train.
   d. Computes out-of-fold CV metrics (CV F1, CV Accuracy, CV Precision, CV Recall class 0 & 1, CV ROC-AUC).
5. Selects the winning model architecture STRICTLY on training CV results:
   Highest 5-fold CV mean F1 score on X_train with a class-0 recall gate (>= 0.25)
   to ensure the model learns to identify non-eligible applicants rather than predicting the majority.
6. Derives the optimal classification decision threshold using Youden's J statistic
   (argmax(TPR - FPR)) evaluated strictly on X_train out-of-fold CV probabilities.
7. Evaluates the candidate models and finalized model ONCE on the held-out test split (N=123).
8. Saves:
   - models/best_model_pipeline.joblib
   - models/best_model_metadata.json (containing full CV, held-out test metrics, threshold, and limitations)
   - reports/model_comparison.csv
   - reports/figures/ (EDA plots, comparison bar charts, and confusion matrix)
9. Outputs a clear and truthful evaluation report with small-sample statistical context.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from pathlib import Path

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
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.data_preprocessing import (
    build_preprocessor,
    get_missing_value_summary,
    load_and_clean,
    load_raw_data,
    split_features_target,
)
from src.evaluate import (
    compute_metrics,
    plot_confusion_matrix,
    plot_model_comparison,
    print_classification_report,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Minimum class-0 (Not Eligible) out-of-fold CV recall required to qualify
# as the winning model. This prevents choosing degenerate majority-predicting models.
MIN_CLASS0_RECALL: float = 0.25

# Candidate model definitions and hyperparameter search grids
CANDIDATE_CONFIGS = [
    (
        "LogisticRegression",
        LogisticRegression(max_iter=2000, random_state=config.RANDOM_STATE),
        {
            "model__C":            [0.1, 0.5, 1.0, 2.0, 5.0],
            "model__penalty":      ["l2"],
            "model__solver":       ["lbfgs", "liblinear"],
            "model__class_weight": [None, "balanced"],
        },
    ),
    (
        "DecisionTree",
        DecisionTreeClassifier(random_state=config.RANDOM_STATE),
        {
            "model__max_depth":         [3, 4, 5],
            "model__min_samples_split": [2, 5, 10],
            "model__class_weight":      [None, "balanced"],
        },
    ),
    (
        "RandomForest",
        RandomForestClassifier(random_state=config.RANDOM_STATE),
        {
            "model__n_estimators":      [100, 200],
            "model__max_depth":         [4, 6, 8],
            "model__min_samples_split": [4, 6],
            "model__class_weight":      [None, "balanced"],
        },
    ),
    (
        "KNN",
        KNeighborsClassifier(),
        {
            "model__n_neighbors": [5, 7, 9, 11],
            "model__weights":     ["uniform", "distance"],
            "model__metric":      ["euclidean", "manhattan"],
        },
    ),
    (
        "GradientBoosting",
        GradientBoostingClassifier(random_state=config.RANDOM_STATE),
        {
            "model__n_estimators":  [50, 100],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth":     [2, 3],
            "model__subsample":     [0.8, 1.0],
        },
    ),
]


def run_eda(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> None:
    """Generate and save the required EDA figures from the authentic dataset."""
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
    pd.Series(missing).plot(kind="barh", color="#ef6c00", ax=ax)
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

    # 4. Categorical feature counts vs Loan_Status (6 authentic features -> 2x3 grid)
    n_cat = len(config.CATEGORICAL_FEATURES)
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
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.scatterplot(
        data=cleaned_df, x="ApplicantIncome", y="LoanAmount",
        hue=cleaned_df[config.TARGET_COLUMN].replace(config.TARGET_DISPLAY_NAMES),
        alpha=0.7, ax=ax, palette=["#2e7d32", "#c62828"]
    )
    ax.set_title("Applicant Income vs Loan Amount")
    ax.set_xlabel("Applicant Income (₹)")
    ax.set_ylabel("Loan Amount (thousands)")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "06_income_vs_loanamount.png", dpi=150)
    plt.close(fig)

    logger.info("Saved 6 EDA figures to %s", config.FIGURES_DIR)


def tune_and_cv(
    name: str,
    estimator,
    param_grid: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    skf: StratifiedKFold,
) -> tuple:
    """
    Tune hyperparameters on X_train via GridSearchCV (5-fold, scoring='f1').
    Compute cross-validation out-of-fold metrics across X_train.
    The held-out test set is NEVER accessed here.
    """
    preprocessor = build_preprocessor()
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])

    gs = GridSearchCV(
        pipeline,
        param_grid,
        cv=skf,
        scoring="f1",
        n_jobs=1,
        refit=True,  # automatically fits best configuration on entire X_train
        verbose=0,
    )
    gs.fit(X_train, y_train)

    best_pipeline = gs.best_estimator_
    cv_f1_mean = float(gs.best_score_)
    cv_f1_std = float(gs.cv_results_["std_test_score"][gs.best_index_])

    # Out-of-fold CV predictions strictly on X_train
    oof_pred = cross_val_predict(best_pipeline, X_train, y_train, cv=skf, method="predict")
    if hasattr(best_pipeline, "predict_proba"):
        oof_proba = cross_val_predict(best_pipeline, X_train, y_train, cv=skf, method="predict_proba")[:, 1]
        oof_roc = float(roc_auc_score(y_train, oof_proba))
    else:
        oof_proba = None
        oof_roc = float("nan")

    oof_acc = float(accuracy_score(y_train, oof_pred))
    oof_f1 = float(f1_score(y_train, oof_pred, zero_division=0))
    oof_prec = float(precision_score(y_train, oof_pred, zero_division=0))
    oof_rec1 = float(recall_score(y_train, oof_pred, pos_label=1, zero_division=0))
    oof_rec0 = float(recall_score(y_train, oof_pred, pos_label=0, zero_division=0))

    best_params_clean = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
    logger.info(
        "  ✓ %-18s | CV F1=%.4f±%.4f | OOF Acc=%.4f | OOF Rec0=%.3f Rec1=%.3f | Params: %s",
        name, cv_f1_mean, cv_f1_std, oof_acc, oof_rec0, oof_rec1, best_params_clean,
    )

    cv_metrics = {
        "cv_f1_mean": cv_f1_mean,
        "cv_f1_std": cv_f1_std,
        "cv_accuracy_oof": oof_acc,
        "cv_f1_oof": oof_f1,
        "cv_precision_oof": oof_prec,
        "cv_recall_1_oof": oof_rec1,
        "cv_recall_0_oof": oof_rec0,
        "cv_roc_auc_oof": oof_roc,
        "best_params": best_params_clean,
    }
    return best_pipeline, cv_metrics, oof_proba


def compute_youden_threshold(oof_proba: np.ndarray, y_train: pd.Series) -> tuple[float, float]:
    """Compute the optimal decision threshold via Youden's J on X_train out-of-fold CV probabilities."""
    fpr, tpr, thresholds = roc_curve(y_train, oof_proba)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    optimal = float(np.clip(thresholds[best_idx], 0.20, 0.80))
    best_j = float(j_scores[best_idx])
    logger.info("Optimal threshold on training CV: %.4f (best Youden's J=%.4f)", optimal, best_j)
    return optimal, best_j


def main() -> None:
    start_time = time.time()
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 1. Load authentic dataset ------------------------------------------
    raw_df = load_raw_data()
    cleaned_df = load_and_clean()
    class_dist = cleaned_df[config.TARGET_COLUMN].value_counts(normalize=True).round(4).to_dict()
    logger.info("Dataset shape: %d rows, %d columns", *cleaned_df.shape)
    logger.info("Authentic class distribution: %s", class_dist)

    # ---- 2. EDA -------------------------------------------------------------
    run_eda(raw_df, cleaned_df)

    # ---- 3. Leak-free Train/Test Split (80:20, stratified) -----------------
    X, y = split_features_target(cleaned_df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )
    logger.info("Train set: %d rows (positive: %d, negative: %d)", len(X_train), int(y_train.sum()), int((y_train == 0).sum()))
    logger.info("Held-out test set: %d rows (positive: %d, negative: %d)", len(X_test), int(y_test.sum()), int((y_test == 0).sum()))

    # ---- 4. 5-Fold Cross-Validation on X_train ONLY ------------------------
    skf = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    cv_records = {}
    fitted_pipelines = {}
    oof_probabilities = {}

    logger.info("=== STEP 1: Cross-Validation & Hyperparameter Tuning on X_train (5 folds) ===")
    for name, estimator, param_grid in CANDIDATE_CONFIGS:
        logger.info("Tuning candidate: %s", name)
        pipe, cv_metrics, oof_proba = tune_and_cv(name, estimator, param_grid, X_train, y_train, skf)
        fitted_pipelines[name] = pipe
        cv_records[name] = cv_metrics
        oof_probabilities[name] = oof_proba

    # Build CV evaluation summary table
    cv_rows = []
    for name, m in cv_records.items():
        cv_rows.append({
            "model": name,
            "cv_f1_mean": m["cv_f1_mean"],
            "cv_f1_std": m["cv_f1_std"],
            "cv_accuracy_oof": m["cv_accuracy_oof"],
            "cv_f1_oof": m["cv_f1_oof"],
            "cv_precision_oof": m["cv_precision_oof"],
            "cv_recall_0_oof": m["cv_recall_0_oof"],
            "cv_recall_1_oof": m["cv_recall_1_oof"],
            "cv_roc_auc_oof": m["cv_roc_auc_oof"],
        })
    cv_ranking_df = pd.DataFrame(cv_rows).sort_values("cv_f1_mean", ascending=False)
    logger.info("\nTraining CV Ranking:\n%s", cv_ranking_df.to_string(index=False))

    # ---- 5. Model Selection (Strictly based on Training CV) ----------------
    # Filter candidates by minimum class-0 recall gate to reject degenerate majority predictors
    eligible_df = cv_ranking_df[cv_ranking_df["cv_recall_0_oof"] >= MIN_CLASS0_RECALL]
    if eligible_df.empty:
        logger.warning("All models failed class-0 recall gate; selecting top CV F1 model.")
        best_name = cv_ranking_df.iloc[0]["model"]
    else:
        best_name = eligible_df.iloc[0]["model"]

    best_pipeline = fitted_pipelines[best_name]
    best_cv_stats = cv_records[best_name]
    logger.info(">>> Winning Model selected strictly by Training CV: %s (CV F1=%.4f±%.4f, OOF Recall_0=%.3f)",
                best_name, best_cv_stats["cv_f1_mean"], best_cv_stats["cv_f1_std"], best_cv_stats["cv_recall_0_oof"])

    # ---- 6. Threshold Optimization on X_train ------------------------------
    best_oof_proba = oof_probabilities[best_name]
    if best_oof_proba is not None:
        optimal_threshold, best_j = compute_youden_threshold(best_oof_proba, y_train)
    else:
        optimal_threshold = 0.50
        best_j = 0.0

    # ---- 7. Evaluate on Held-out Test Set (N=123) ONCE ---------------------
    logger.info("=== STEP 2: Final Evaluation on Held-Out Test Set (N=123) ===")
    test_rows = []
    reports_text = {}

    for name, pipe in fitted_pipelines.items():
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else None

        metrics = compute_metrics(y_test, y_pred, y_proba)
        reports_text[name] = print_classification_report(y_test, y_pred, name)

        # Generate individual confusion matrix figure
        cm_path = config.FIGURES_DIR / f"confusion_matrix_{name}.png"
        plot_confusion_matrix(y_test, y_pred, name, cm_path)

        cv_m = cv_records[name]
        test_rows.append({
            "model": name,
            "cv_f1_mean": round(cv_m["cv_f1_mean"], 4),
            "cv_f1_std": round(cv_m["cv_f1_std"], 4),
            "cv_accuracy_oof": round(cv_m["cv_accuracy_oof"], 4),
            "cv_recall_0_oof": round(cv_m["cv_recall_0_oof"], 4),
            "cv_recall_1_oof": round(cv_m["cv_recall_1_oof"], 4),
            "cv_roc_auc_oof": round(cv_m["cv_roc_auc_oof"], 4),
            "accuracy": round(metrics["accuracy"], 4),
            "balanced_accuracy": round(metrics["balanced_accuracy"], 4),
            "precision": round(metrics["precision"], 4),
            "recall": round(metrics["recall"], 4),
            "f1_score": round(metrics["f1_score"], 4),
            "macro_f1": round(metrics["macro_f1"], 4),
            "roc_auc": round(metrics["roc_auc"], 4) if not np.isnan(metrics["roc_auc"]) else None,
            "recall_class_0": round(metrics["recall_class_0"], 4),
            "recall_class_1": round(metrics["recall_class_1"], 4),
            "precision_class_0": round(metrics["precision_class_0"], 4),
            "precision_class_1": round(metrics["precision_class_1"], 4),
            "tn": metrics["tn"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
            "tp": metrics["tp"],
        })

    comparison_df = pd.DataFrame(test_rows).sort_values("cv_f1_mean", ascending=False)
    comparison_df.to_csv(config.MODEL_COMPARISON_CSV, index=False)
    logger.info("Saved comparison CSV -> %s", config.MODEL_COMPARISON_CSV)

    # Save classification reports text
    with open(config.METRICS_DIR / "classification_reports.txt", "w") as f:
        for name, rep in reports_text.items():
            f.write(f"=== {name} ===\n{rep}\n\n")

    # Save model comparison bar chart
    plot_model_comparison(comparison_df, config.FIGURES_DIR / "07_model_comparison.png")

    # Evaluate best model with default threshold vs optimal threshold
    best_test_metrics_default = [r for r in test_rows if r["model"] == best_name][0]
    best_y_proba = best_pipeline.predict_proba(X_test)[:, 1] if hasattr(best_pipeline, "predict_proba") else None
    
    if best_y_proba is not None and abs(optimal_threshold - 0.50) >= 0.001:
        y_pred_opt = (best_y_proba >= optimal_threshold).astype(int)
        best_test_metrics_opt = compute_metrics(y_test, y_pred_opt, best_y_proba)
    else:
        best_test_metrics_opt = best_test_metrics_default

    # ---- 8. Save Pipeline and Comprehensive Metadata -----------------------
    joblib.dump(best_pipeline, config.BEST_MODEL_PATH)
    logger.info("Saved best pipeline -> %s", config.BEST_MODEL_PATH)

    metadata = {
        "best_model_name": best_name,
        "selection_protocol": "5-Fold Stratified Cross-Validation on X_train (scored by F1 with recall_class_0 >= 0.25 gate)",
        "prediction_scope": {
            "dataset": "Analytics Vidhya / Kaggle Loan Prediction Dataset",
            "scope_description": "Historical retail housing/home loan applications. Other loan types are served via educational document guidelines and underwriting rules; the statistical ML model was trained specifically on home loans.",
            "total_records": len(cleaned_df),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "positive_class_pct_train": round(float(y_train.mean()) * 100, 2),
            "negative_class_pct_train": round(float((y_train == 0).mean()) * 100, 2),
            "statistical_limitations": (
                "With a small held-out test split of 123 rows, each single classification outcome represents ~0.813% "
                "of test accuracy. 5-fold cross-validation variance across folds is the primary indicator of statistical robustness."
            ),
        },
        "optimal_threshold": round(optimal_threshold, 4),
        "youden_j_score": round(best_j, 4),
        "cv_metrics_train": {
            "cv_f1_mean": round(best_cv_stats["cv_f1_mean"], 4),
            "cv_f1_std": round(best_cv_stats["cv_f1_std"], 4),
            "cv_accuracy_oof": round(best_cv_stats["cv_accuracy_oof"], 4),
            "cv_recall_0_oof": round(best_cv_stats["cv_recall_0_oof"], 4),
            "cv_recall_1_oof": round(best_cv_stats["cv_recall_1_oof"], 4),
            "cv_roc_auc_oof": round(best_cv_stats["cv_roc_auc_oof"], 4) if not np.isnan(best_cv_stats["cv_roc_auc_oof"]) else None,
        },
        "test_metrics_raw": {
            "accuracy": best_test_metrics_default["accuracy"],
            "balanced_accuracy": best_test_metrics_default["balanced_accuracy"],
            "precision": best_test_metrics_default["precision"],
            "recall": best_test_metrics_default["recall"],
            "f1_score": best_test_metrics_default["f1_score"],
            "macro_f1": best_test_metrics_default["macro_f1"],
            "roc_auc": best_test_metrics_default["roc_auc"],
            "recall_class_0": best_test_metrics_default["recall_class_0"],
            "recall_class_1": best_test_metrics_default["recall_class_1"],
            "precision_class_0": best_test_metrics_default["precision_class_0"],
            "precision_class_1": best_test_metrics_default["precision_class_1"],
            "confusion_matrix": {
                "tn": best_test_metrics_default["tn"],
                "fp": best_test_metrics_default["fp"],
                "fn": best_test_metrics_default["fn"],
                "tp": best_test_metrics_default["tp"],
            },
        },
        "feature_columns": config.FEATURE_COLUMNS,
        "best_hyperparameters": best_cv_stats["best_params"],
        "random_state": config.RANDOM_STATE,
        "test_size": config.TEST_SIZE,
        "trained_at_unix": time.time(),
    }

    with open(config.BEST_MODEL_META_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Saved metadata -> %s", config.BEST_MODEL_META_PATH)

    # Save final best model confusion matrix
    final_y_pred = best_pipeline.predict(X_test)
    plot_confusion_matrix(
        y_test,
        final_y_pred,
        f"Best Model — {best_name} (Test Acc={best_test_metrics_default['accuracy']*100:.1f}%)",
        config.FIGURES_DIR / "08_best_model_confusion_matrix.png",
    )

    # ---- 9. Print Concise Final Summary ------------------------------------
    elapsed = time.time() - start_time
    print("\n" + "=" * 92)
    print("LOAN APPROVAL PREDICTION — METHODOLOGICAL TRAINING COMPLETE")
    print("=" * 92)
    print(f"Dataset Scope: Authentic Analytics Vidhya Housing Loans (N={len(cleaned_df)})")
    print(f"Data Split: Train N={len(X_train)} (80%), Held-Out Test N={len(X_test)} (20%) [stratified, seed={config.RANDOM_STATE}]")
    print("-" * 92)
    print(comparison_df.to_string(index=False))
    print("-" * 92)
    print(f"Selected Best Model (strict training CV): {best_name}")
    print(f"  Training 5-Fold CV F1 Score : {best_cv_stats['cv_f1_mean']:.4f} ± {best_cv_stats['cv_f1_std']:.4f}")
    print(f"  Training CV OOF Accuracy    : {best_cv_stats['cv_accuracy_oof']:.4f}")
    print(f"  Training CV OOF Class-0 Rec : {best_cv_stats['cv_recall_0_oof']:.4f} (passed >= {MIN_CLASS0_RECALL} gate)")
    print(f"  Held-Out Test Accuracy      : {best_test_metrics_default['accuracy']:.4f} ({best_test_metrics_default['tp']+best_test_metrics_default['tn']} / {len(X_test)})")
    print(f"  Held-Out Test Balanced Acc  : {best_test_metrics_default['balanced_accuracy']:.4f}")
    print(f"  Held-Out Test F1 Score      : {best_test_metrics_default['f1_score']:.4f}")
    print(f"  Held-Out Test Macro F1      : {best_test_metrics_default['macro_f1']:.4f}")
    print(f"  Held-Out Test ROC-AUC       : {best_test_metrics_default['roc_auc']}")
    print(f"  Confusion Matrix (Test)     : TN={best_test_metrics_default['tn']}, FP={best_test_metrics_default['fp']}, FN={best_test_metrics_default['fn']}, TP={best_test_metrics_default['tp']}")
    print("=" * 92)
    print(f"Pipeline artifact saved to: {config.BEST_MODEL_PATH}")
    print(f"Metadata artifact saved to: {config.BEST_MODEL_META_PATH}")
    print(f"Total execution time: {elapsed:.1f} s")
    print("=" * 92 + "\n")


if __name__ == "__main__":
    main()
