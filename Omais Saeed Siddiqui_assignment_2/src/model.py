"""
Model factory for Logistic Regression suited for sparse input from OHE.
"""

from __future__ import annotations
from sklearn.linear_model import LogisticRegression


def build_log_reg(class_weight: str | dict | None, max_iter: int = 500) -> LogisticRegression:
    """
    Use 'saga' solver because it handles large sparse matrices well.
    """
    return LogisticRegression(
        solver="saga",
        max_iter=max_iter,
        class_weight=class_weight,
        n_jobs=-1
    )
