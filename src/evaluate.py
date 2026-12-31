"""
src/evaluate.py

Evaluation, cost-based threshold optimization, calibration plotting,
and group fairness utilities shared by `src/train.py` and standalone
`python -m src.evaluate`.

All numbers returned by these functions come from scikit-learn metric
functions run against real predictions -- nothing here is hard-coded.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import joblib
import matplotlib
matplotlib.use("Agg")  # headless / server-safe backend, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def compute_metrics(
    y_true,
    y_pred,
    y_proba=None,
    cost_fp: float = config.COST_FALSE_APPROVAL,
    cost_fn: float = config.COST_FALSE_REJECTION,
) -> Dict[str, float]:
    """
    Compute the full credit evaluation metric set:
    - Overall accuracy, balanced accuracy, F1 (Eligible), macro-F1
    - Default class (0 = Not Eligible) precision, recall, F1, and PR-AUC
    - Eligible class (1) precision, recall, F1, and PR-AUC
    - ROC-AUC, Brier score (calibration quality), and expected misclassification cost
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    prec_0 = float(precision_score(y_true_arr, y_pred_arr, pos_label=0, zero_division=0))
    rec_0 = float(recall_score(y_true_arr, y_pred_arr, pos_label=0, zero_division=0))
    f1_0 = float(f1_score(y_true_arr, y_pred_arr, pos_label=0, zero_division=0))

    prec_1 = float(precision_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    rec_1 = float(recall_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    f1_1 = float(f1_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))

    n_total = max(1, len(y_true_arr))
    expected_cost = float((fp * cost_fp + fn * cost_fn) / n_total)

    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_arr, y_pred_arr)),
        "precision": prec_1,
        "recall": rec_1,
        "f1_score": f1_1,
        "macro_f1": float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        "precision_class_0": prec_0,
        "recall_class_0": rec_0,
        "f1_class_0": f1_0,
        "precision_class_1": prec_1,
        "recall_class_1": rec_1,
        "f1_class_1": f1_1,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "expected_cost": expected_cost,
    }

    if y_proba is not None and len(np.unique(y_true_arr)) > 1:
        y_prob_arr = np.asarray(y_proba, dtype=float)
        metrics["roc_auc"] = float(roc_auc_score(y_true_arr, y_prob_arr))
        metrics["pr_auc"] = float(average_precision_score(y_true_arr, y_prob_arr))
        metrics["pr_auc_default"] = float(average_precision_score(1 - y_true_arr, 1.0 - y_prob_arr))
        metrics["brier_score"] = float(brier_score_loss(y_true_arr, y_prob_arr))
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")
        metrics["pr_auc_default"] = float("nan")
        metrics["brier_score"] = float("nan")

    return metrics


def select_cost_optimal_threshold(
    y_true,
    y_proba,
    cost_false_approval: float = config.COST_FALSE_APPROVAL,
    cost_false_rejection: float = config.COST_FALSE_REJECTION,
) -> Dict[str, Any]:
    """
    Select the decision threshold t on P(Eligible) that minimizes expected
    misclassification cost on training out-of-fold probabilities:

        Total Cost(t) = FP(t) * cost_false_approval + FN(t) * cost_false_rejection

    where FP is approving a default/ineligible applicant (y=0, pred=1) and
    FN is rejecting an eligible applicant (y=1, pred=0).
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_proba, dtype=float)
    thresholds = np.round(np.linspace(0.05, 0.95, 91), 4)

    costs: List[float] = []
    for t in thresholds:
        y_pred_t = (y_prob_arr >= t).astype(int)
        fp = int(np.sum((y_true_arr == 0) & (y_pred_t == 1)))
        fn = int(np.sum((y_true_arr == 1) & (y_pred_t == 0)))
        costs.append((fp * cost_false_approval + fn * cost_false_rejection) / max(1, len(y_true_arr)))

    costs_arr = np.asarray(costs, dtype=float)
    min_cost = float(np.min(costs_arr))
    best_indices = np.where(np.isclose(costs_arr, min_cost, atol=1e-12))[0]
    # Deterministic tie-break: pick candidate closest to 0.50
    best_idx = int(best_indices[np.argmin(np.abs(thresholds[best_indices] - 0.50))])
    optimal_threshold = float(thresholds[best_idx])

    y_pred_050 = (y_prob_arr >= 0.50).astype(int)
    fp_050 = int(np.sum((y_true_arr == 0) & (y_pred_050 == 1)))
    fn_050 = int(np.sum((y_true_arr == 1) & (y_pred_050 == 0)))
    cost_at_050 = float((fp_050 * cost_false_approval + fn_050 * cost_false_rejection) / max(1, len(y_true_arr)))

    logger.info(
        "Cost-based threshold optimization (FP cost=%.2f, FN cost=%.2f): "
        "optimal_t=%.2f (expected cost=%.4f vs %.4f at t=0.50)",
        cost_false_approval, cost_false_rejection, optimal_threshold, min_cost, cost_at_050,
    )

    return {
        "optimal_threshold": optimal_threshold,
        "min_expected_cost": min_cost,
        "cost_at_050": cost_at_050,
        "cost_false_approval": float(cost_false_approval),
        "cost_false_rejection": float(cost_false_rejection),
        "thresholds": thresholds.tolist(),
        "expected_costs": [round(float(c), 6) for c in costs_arr],
    }


def compute_fairness_metrics(
    df_features: pd.DataFrame,
    y_true,
    y_pred,
    y_proba=None,
    sensitive_columns: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluate group fairness metrics across protected demographic attributes
    (Gender and Married) on held-out predictions.
    """
    sensitive_columns = sensitive_columns or list(config.FAIRNESS_ATTRIBUTES)
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    y_prob_arr = np.asarray(y_proba, dtype=float) if y_proba is not None else None

    rows: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {}

    for col in sensitive_columns:
        if col not in df_features.columns:
            logger.warning("Fairness attribute %s not found in features; skipping.", col)
            continue

        group_series = df_features[col].fillna("Missing").astype(str).reset_index(drop=True)
        unique_groups = sorted(group_series.unique().tolist())

        sel_rates: Dict[str, float] = {}
        tprs: Dict[str, float] = {}
        fprs: Dict[str, float] = {}
        precisions: Dict[str, float] = {}

        for grp in unique_groups:
            mask = (group_series == grp).to_numpy()
            n_grp = int(np.sum(mask))
            if n_grp == 0:
                continue

            yt = y_true_arr[mask]
            yp = y_pred_arr[mask]
            cm = confusion_matrix(yt, yp, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()

            sel_rate = float(np.mean(yp == 1))
            tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
            fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")
            rec0 = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
            prec1 = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
            prec0 = float(tn / (tn + fn)) if (tn + fn) > 0 else float("nan")
            acc = float(accuracy_score(yt, yp))

            roc_val = float("nan")
            pr_def_val = float("nan")
            if y_prob_arr is not None and len(np.unique(yt)) > 1:
                ypr = y_prob_arr[mask]
                roc_val = float(roc_auc_score(yt, ypr))
                pr_def_val = float(average_precision_score(1 - yt, 1.0 - ypr))

            sel_rates[grp] = sel_rate
            if not np.isnan(tpr):
                tprs[grp] = tpr
            if not np.isnan(fpr):
                fprs[grp] = fpr
            if not np.isnan(prec1):
                precisions[grp] = prec1

            rows.append({
                "attribute": col,
                "group": grp,
                "count": n_grp,
                "positive_rate_eligible": round(sel_rate, 4),
                "accuracy": round(acc, 4),
                "tpr_eligible_recall": round(tpr, 4) if not np.isnan(tpr) else None,
                "fpr": round(fpr, 4) if not np.isnan(fpr) else None,
                "precision_eligible": round(prec1, 4) if not np.isnan(prec1) else None,
                "recall_default_class_0": round(rec0, 4) if not np.isnan(rec0) else None,
                "precision_default_class_0": round(prec0, 4) if not np.isnan(prec0) else None,
                "roc_auc": round(roc_val, 4) if not np.isnan(roc_val) else None,
                "pr_auc_default": round(pr_def_val, 4) if not np.isnan(pr_def_val) else None,
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            })

        # Compute cross-group parity gaps
        dp_diff = (max(sel_rates.values()) - min(sel_rates.values())) if len(sel_rates) >= 2 else 0.0
        di_ratio = (
            min(sel_rates.values()) / max(sel_rates.values())
            if len(sel_rates) >= 2 and max(sel_rates.values()) > 0
            else 1.0
        )
        eod = (max(tprs.values()) - min(tprs.values())) if len(tprs) >= 2 else 0.0
        fpr_diff = (max(fprs.values()) - min(fprs.values())) if len(fprs) >= 2 else 0.0
        eq_odds = max(eod, fpr_diff)
        pp_diff = (max(precisions.values()) - min(precisions.values())) if len(precisions) >= 2 else 0.0

        summary[col] = {
            "groups": [r for r in rows if r["attribute"] == col],
            "demographic_parity_difference": round(float(dp_diff), 4),
            "disparate_impact_ratio": round(float(di_ratio), 4),
            "passes_four_fifths_rule": bool(di_ratio >= 0.80),
            "equal_opportunity_difference": round(float(eod), 4),
            "fpr_difference": round(float(fpr_diff), 4),
            "equalized_odds_difference": round(float(eq_odds), 4),
            "predictive_parity_difference": round(float(pp_diff), 4),
        }

    return {"rows": rows, "summary": summary}


def save_fairness_reports(
    fairness_result: Dict[str, Any],
    csv_path: Path = config.FAIRNESS_CSV,
    json_path: Path = config.FAIRNESS_JSON,
    fig_path: Optional[Path] = None,
) -> None:
    """Persist fairness CSV, JSON summary, and optional group-fairness bar chart."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows = fairness_result.get("rows", [])
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    logger.info("Saved fairness metrics CSV -> %s", csv_path)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(fairness_result, f, indent=2)
    logger.info("Saved fairness report JSON -> %s", json_path)

    if fig_path is not None and not df.empty:
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        attrs = df["attribute"].unique().tolist()
        fig, axes = plt.subplots(1, len(attrs), figsize=(6 * max(1, len(attrs)), 4.5), squeeze=False)
        for idx, attr in enumerate(attrs):
            ax = axes[0, idx]
            sub = df[df["attribute"] == attr].set_index("group")[
                ["positive_rate_eligible", "tpr_eligible_recall", "recall_default_class_0"]
            ]
            sub.columns = ["Selection Rate", "TPR (Eligible)", "Recall (Default Class 0)"]
            sub.plot(kind="bar", ax=ax, ylim=(0, 1.08))
            ax.set_title(f"Fairness Metrics by {attr}")
            ax.set_ylabel("Rate")
            ax.set_xlabel(attr)
            ax.legend(fontsize=8, loc="lower right")
            ax.tick_params(axis="x", rotation=0)
        fig.tight_layout()
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        logger.info("Saved fairness figure -> %s", fig_path)


def plot_calibration_and_cost(
    y_train_oof,
    proba_uncal_oof,
    proba_cal_oof,
    cost_result: Dict[str, Any],
    cal_fig_path: Path,
    cost_fig_path: Path,
) -> None:
    """Save reliability diagram (before/after calibration) and cost-threshold curve."""
    cal_fig_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Reliability Diagram
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    if proba_uncal_oof is not None:
        frac_u, mean_u = calibration_curve(y_train_oof, proba_uncal_oof, n_bins=8, strategy="quantile")
        ax.plot(mean_u, frac_u, "s-", label="Uncalibrated OOF")
    frac_c, mean_c = calibration_curve(y_train_oof, proba_cal_oof, n_bins=8, strategy="quantile")
    ax.plot(mean_c, frac_c, "o-", label=f"Calibrated OOF ({config.CALIBRATION_METHOD})")
    ax.set_title("Probability Calibration Curve (Training OOF)")
    ax.set_xlabel("Mean Predicted Probability P(Eligible)")
    ax.set_ylabel("Observed Positive Fraction")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(cal_fig_path, dpi=150)
    plt.close(fig)
    logger.info("Saved calibration curve -> %s", cal_fig_path)

    # 2. Cost vs Threshold Curve
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(cost_result["thresholds"], cost_result["expected_costs"], color="#1565c0", linewidth=2)
    opt_t = cost_result["optimal_threshold"]
    min_c = cost_result["min_expected_cost"]
    ax.axvline(opt_t, color="#c62828", linestyle="--", label=f"Cost-Optimal Threshold = {opt_t:.2f} (Cost={min_c:.3f})")
    ax.axvline(0.50, color="#616161", linestyle=":", label=f"Default 0.50 (Cost={cost_result['cost_at_050']:.3f})")
    ax.set_title(
        f"Expected Misclassification Cost vs Threshold\n"
        f"(False Approval Cost={cost_result['cost_false_approval']:.1f}, "
        f"False Rejection Cost={cost_result['cost_false_rejection']:.1f})"
    )
    ax.set_xlabel("Decision Threshold on Calibrated P(Eligible)")
    ax.set_ylabel("Expected Cost per Applicant")
    ax.legend(loc="upper center", fontsize=8)
    fig.tight_layout()
    fig.savefig(cost_fig_path, dpi=150)
    plt.close(fig)
    logger.info("Saved cost-threshold curve -> %s", cost_fig_path)


def cross_validate_f1(pipeline, X_train, y_train, folds: int = config.CV_FOLDS) -> Dict[str, float]:
    """Stratified k-fold CV on the TRAINING split only (model-selection signal,
    never touches the held-out test set)."""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=config.RANDOM_STATE)
    scores = cross_val_score(pipeline, X_train, y_train, cv=skf, scoring="f1")
    return {"cv_f1_mean": float(scores.mean()), "cv_f1_std": float(scores.std())}


def plot_confusion_matrix(y_true, y_pred, model_name: str, save_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["Not Eligible", "Eligible"],
        yticklabels=["Not Eligible", "Eligible"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {model_name} (test set)")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Saved confusion matrix for %s -> %s", model_name, save_path)


def plot_model_comparison(comparison_df: pd.DataFrame, save_path: Path) -> None:
    metrics_to_plot = [
        c for c in ["roc_auc", "pr_auc_default", "recall_class_0", "precision_class_0", "f1_score"]
        if c in comparison_df.columns
    ]
    plot_df = comparison_df.set_index("model")[metrics_to_plot]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    plot_df.plot(kind="bar", ax=ax)
    ax.set_title("Held-Out Test Metric Comparison Across Candidate Models")
    ax.set_ylabel("Score")
    ax.set_xlabel("Model")
    ax.set_ylim(0, 1.08)
    ax.legend(loc="lower right", ncol=3, fontsize=8)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Saved model comparison chart -> %s", save_path)


def print_classification_report(y_true, y_pred, model_name: str) -> str:
    report = str(classification_report(
        y_true, y_pred, target_names=["Not Eligible", "Eligible"], zero_division="warn"
    ))
    logger.info("Classification report for %s:\n%s", model_name, report)
    return report


def evaluate_saved_pipeline() -> None:
    """
    Standalone entry point: `python -m src.evaluate`
    Reloads the saved best calibrated pipeline and the raw dataset, re-creates
    the SAME test split (identical random_state), applies the saved cost-optimal
    threshold from metadata, and reports metrics without retraining.
    """
    from src.data_preprocessing import load_and_clean, split_features_target
    from src.predict import verify_model_integrity
    from sklearn.model_selection import train_test_split

    verify_model_integrity()

    df = load_and_clean()
    X, y = split_features_target(df)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )

    threshold = 0.50
    if config.BEST_MODEL_META_PATH.exists():
        with open(config.BEST_MODEL_META_PATH, encoding="utf-8") as f:
            meta = json.load(f)
        threshold = float(meta.get("optimal_threshold", 0.50))

    pipeline = joblib.load(config.BEST_MODEL_PATH)
    if hasattr(pipeline, "predict_proba"):
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)
    else:
        y_proba = None
        y_pred = pipeline.predict(X_test)

    metrics = compute_metrics(y_test, y_pred, y_proba)
    print(f"\nRe-evaluation of saved best pipeline on held-out test set (threshold={threshold:.4f}):")
    for k, v in metrics.items():
        if isinstance(v, float) and np.isnan(v):
            print(f"  {k}: n/a")
        elif isinstance(v, int):
            print(f"  {k}: {v}")
        else:
            print(f"  {k}: {v:.4f}")
    print()
    print_classification_report(y_test, y_pred, "Saved Best Model")


if __name__ == "__main__":
    evaluate_saved_pipeline()
