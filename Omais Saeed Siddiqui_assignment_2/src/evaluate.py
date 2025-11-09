"""
Evaluation utilities:
- metrics, confusion matrix
- ROC/PR curves
- threshold sweep & best threshold by F1
- export helpers
"""

from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, precision_recall_curve
)


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist()
    }


def threshold_sweep(y_true, y_prob, thresholds=None) -> pd.DataFrame:
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)
    rows = []
    for th in thresholds:
        m = compute_metrics(y_true, y_prob, threshold=float(th))
        rows.append({k: m[k] for k in ["threshold", "precision", "recall", "f1"]})
    return pd.DataFrame(rows)


def pick_best_threshold_by_f1(th_df: pd.DataFrame) -> float:
    idx = th_df["f1"].idxmax()
    return float(th_df.loc[idx, "threshold"])


def save_curves(y_true, y_prob, fig_dir: str | Path) -> None:
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(fig_dir / "roc_curve.png")
    plt.close()

    # Precision-Recall
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    plt.figure()
    plt.plot(rec, prec)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.tight_layout()
    plt.savefig(fig_dir / "pr_curve.png")
    plt.close()


def export_artifacts(
    out_dir: str | Path,
    metrics: dict,
    th_df: pd.DataFrame,
    coef_df: pd.DataFrame
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # metrics.json
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    # threshold_metrics.csv
    th_df.to_csv(out / "threshold_metrics.csv", index=False)
    # coefficients.csv
    coef_df.to_csv(out / "coefficients.csv", index=False)


def plot_threshold_tradeoff(th_df: pd.DataFrame, fig_dir: str | Path) -> None:
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.plot(th_df["threshold"], th_df["precision"], label="Precision")
    plt.plot(th_df["threshold"], th_df["recall"], label="Recall")
    plt.plot(th_df["threshold"], th_df["f1"], label="F1")
    plt.xlabel("Decision Threshold")
    plt.ylabel("Score")
    plt.title("Threshold vs Precision/Recall/F1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "threshold_tradeoff.png")
    plt.close()
