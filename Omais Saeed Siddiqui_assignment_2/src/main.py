"""
Main entry point.

Run:
  python src/main.py --data_path src/data/credit_card_approval.csv --out_dir artifacts
  # optional:
  # --target_column TARGET_NAME
  # --skip_plots

This script performs:
- EDA summary (+ optional plots)
- Preprocessing (impute/encode/scale via ColumnTransformer)
- Logistic Regression training (saga, sparse-friendly)
- Coefficients & odds ratios
- Full evaluation (confusion matrix, metrics, ROC-AUC)
- Threshold sweep & recommended threshold by F1
- Saves metrics.json, coefficients.csv, threshold_metrics.csv and figures/
"""

from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

from preprocess import (
    load_data, guess_target_column, binarize_target, drop_sensitive,
    split_train_test, build_preprocessor, get_feature_names
)
from model import build_log_reg
from eda import eda_summary, save_basic_plots
from evaluate import (
    compute_metrics, threshold_sweep, pick_best_threshold_by_f1,
    save_curves, export_artifacts, plot_threshold_tradeoff
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default="data/credit_card_approval.csv", help="Path to CSV dataset")
    ap.add_argument("--target_column", default=None, help="Target column name (optional)")
    ap.add_argument("--out_dir", default="artifacts", help="Output directory for artifacts")
    ap.add_argument("--skip_plots", action="store_true", help="Disable EDA plots")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Load
    df = load_data(args.data_path)

    # Target
    target_col = args.target_column or guess_target_column(df) or df.columns[-1]
    y = binarize_target(df[target_col])
    X = df.drop(columns=[target_col])

    # Responsible modeling: drop sensitive
    X, dropped_sensitive = drop_sensitive(X)

    # EDA (concise)
    summary = eda_summary(X, y)
    print("\n=== EDA Summary ===")
    print(f"Rows: {summary['n_rows']} | Features: {summary['n_features']}")
    print(f"Numeric: {summary['n_numeric']} | Categorical: {summary['n_categorical']}")
    print("Class balance:", summary["class_balance"])
    print("Top missingness:", dict(list(summary["missing_rate_by_col"].items())[:5]))

    if not args.skip_plots:
        save_basic_plots(X, fig_dir)

    # Split
    X_train, X_test, y_train, y_test = split_train_test(X, y, test_size=0.2, random_state=42)

    # Preprocessor
    preprocessor, num_cols, cat_cols = build_preprocessor(X)

    # Model
    imbalance = abs((y == 1).mean() - (y == 0).mean())
    class_weight = "balanced" if imbalance > 0.20 else None
    clf = build_log_reg(class_weight=class_weight, max_iter=500)

    # Pipeline (fit)
    from sklearn.pipeline import Pipeline
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", clf)])
    pipe.fit(X_train, y_train)

    # Coefficients & odds ratios
    feat_names = get_feature_names(preprocessor, num_cols, cat_cols)
    coef = pipe.named_steps["model"].coef_.ravel()
    odds = np.exp(coef)
    coef_df = pd.DataFrame({"feature": feat_names, "coefficient": coef, "odds_ratio": odds})
    coef_df = coef_df.reindex(coef_df["coefficient"].abs().sort_values(ascending=False).index)

    # Predictions
    y_prob = pipe.predict_proba(X_test)[:, 1]

    # Default metrics @ 0.5
    base_metrics = compute_metrics(y_test, y_prob, threshold=0.5)
    base_metrics.update({
        "class_weight": class_weight,
        "target_column": target_col,
        "dropped_sensitive_columns": dropped_sensitive,
        "n_train": int(y_train.shape[0]),
        "n_test": int(y_test.shape[0])
    })

    # Curves & thresholds
    if not args.skip_plots:
        save_curves(y_test, y_prob, fig_dir)

    th_df = threshold_sweep(y_test, y_prob)
    best_th = pick_best_threshold_by_f1(th_df)
    base_metrics["recommended_threshold_by_f1"] = best_th

    if not args.skip_plots:
        plot_threshold_tradeoff(th_df, fig_dir)

    # Export
    export_artifacts(out_dir, base_metrics, th_df, coef_df)

    # Console summary
    print("\n=== Evaluation (threshold=0.5) ===")
    for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "confusion_matrix"]:
        print(f"{k}: {base_metrics[k]}")
    print(f"\nRecommended threshold by F1: {best_th:.2f}")
    print(f"\nArtifacts written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
