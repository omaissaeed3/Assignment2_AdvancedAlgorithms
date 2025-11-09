"""
EDA helpers:
- summarize types, missingness, class balance
- (optional) save a few basic plots to figures/
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def eda_summary(X: pd.DataFrame, y: pd.Series) -> dict:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    summary = {
        "n_rows": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_numeric": len(numeric_cols),
        "n_categorical": len(categorical_cols),
        "missing_rate_by_col": X.isna().mean().sort_values(ascending=False).to_dict(),
        "class_balance": y.value_counts(normalize=True).sort_index().to_dict()
    }
    return summary


def save_basic_plots(X: pd.DataFrame, out_dir: str | Path, max_num_plots: int = 6) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    # Histograms
    for col in numeric_cols[:max_num_plots]:
        plt.figure()
        X[col].dropna().hist(bins=30)
        plt.title(f"Histogram: {col}")
        plt.xlabel(col); plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(out / f"hist_{col}.png")
        plt.close()

    # Boxplots
    for col in numeric_cols[:max_num_plots]:
        plt.figure()
        plt.boxplot(X[col].dropna())
        plt.title(f"Boxplot: {col}")
        plt.ylabel(col)
        plt.tight_layout()
        plt.savefig(out / f"box_{col}.png")
        plt.close()

    # Correlation heatmap if feasible
    if len(numeric_cols) >= 2:
        corr = X[numeric_cols].corr(numeric_only=True)
        plt.figure(figsize=(6, 5))
        im = plt.imshow(corr.values, interpolation="nearest")
        plt.title("Correlation heatmap (numeric features)")
        plt.xticks(range(len(numeric_cols)), numeric_cols, rotation=90)
        plt.yticks(range(len(numeric_cols)), numeric_cols)
        plt.colorbar(im, fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(out / "corr_heatmap.png")
        plt.close()
