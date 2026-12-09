"""
src/evaluate.py

Evaluation utilities shared by train.py (evaluation during training) and
by a standalone `python -m src.evaluate` run (re-evaluating an already
saved pipeline against the test split, without retraining anything).

All numbers returned by these functions come from scikit-learn metric
functions run against real predictions -- nothing here is hard-coded.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Dict

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import joblib
import matplotlib
matplotlib.use("Agg")  # headless / server-safe backend, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, StratifiedKFold

from src import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def compute_metrics(y_true, y_pred, y_proba=None) -> Dict[str, float]:
    """Compute the full metric set required by the evaluation protocol:
    overall accuracy, balanced accuracy, per-class precision and recall,
    binary F1 (Eligible), macro-F1, confusion matrix values, and ROC-AUC."""
    from sklearn.metrics import balanced_accuracy_score
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    prec_0 = float(precision_score(y_true, y_pred, pos_label=0, zero_division=0))
    rec_0 = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))
    f1_0 = float(f1_score(y_true, y_pred, pos_label=0, zero_division=0))

    prec_1 = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec_1 = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(prec_1),
        "recall": float(rec_1),
        "f1_score": float(f1_1),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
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
    }
    if y_proba is not None:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
        except ValueError:
            metrics["roc_auc"] = float("nan")
    else:
        metrics["roc_auc"] = float("nan")
    return metrics


def cross_validate_f1(pipeline, X_train, y_train, folds: int = config.CV_FOLDS) -> Dict[str, float]:
    """Stratified k-fold CV on the TRAINING split only (model-selection signal,
    never touches the held-out test set)."""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=config.RANDOM_STATE)
    scores = cross_val_score(pipeline, X_train, y_train, cv=skf, scoring="f1")
    return {"cv_f1_mean": float(scores.mean()), "cv_f1_std": float(scores.std())}


def plot_confusion_matrix(y_true, y_pred, model_name: str, save_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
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
    metrics_to_plot = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    plot_df = comparison_df.set_index("model")[metrics_to_plot]
    fig, ax = plt.subplots(figsize=(9, 5))
    plot_df.plot(kind="bar", ax=ax)
    ax.set_title("Test-Set Metric Comparison Across Candidate Models")
    ax.set_ylabel("Score")
    ax.set_xlabel("Model")
    ax.set_ylim(0, 1.05)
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
    Reloads the saved best pipeline and the raw dataset, re-creates the
    SAME test split (identical random_state), and reports metrics again
    without retraining -- useful for verifying reproducibility.
    """
    from src.data_preprocessing import load_and_clean, split_features_target
    from sklearn.model_selection import train_test_split

    if not config.BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No saved model found at {config.BEST_MODEL_PATH}. Run "
            "`python -m src.train` first."
        )

    df = load_and_clean()
    X, y = split_features_target(df)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )

    pipeline = joblib.load(config.BEST_MODEL_PATH)
    y_pred = pipeline.predict(X_test)
    y_proba = (
        pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, "predict_proba") else None
    )
    metrics = compute_metrics(y_test, y_pred, y_proba)
    print("\nRe-evaluation of saved best pipeline on the held-out test set:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if not np.isnan(v) else f"  {k}: n/a")
    print()
    print_classification_report(y_test, y_pred, "Saved Best Model")


if __name__ == "__main__":
    evaluate_saved_pipeline()
