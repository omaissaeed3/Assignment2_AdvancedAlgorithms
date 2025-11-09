"""
Preprocessing utilities:
- load_data
- detect/binarize target
- drop sensitive columns
- build ColumnTransformer
- train/test split
- get_feature_names after OHE
"""

from __future__ import annotations
from pathlib import Path
import re
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SENSITIVE_KEYWORDS = ["gender", "sex", "race", "ethnicity", "age", "marital", "religion"]


def load_data(data_path: str | Path) -> pd.DataFrame:
    p = Path(data_path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found at: {p.resolve()}")
    return pd.read_csv(p)


def guess_target_column(df: pd.DataFrame) -> Optional[str]:
    """
    Try to find a binary target by name or by having exactly two unique values.
    """
    name_hits = [c for c in df.columns if re.search(r"(approve|status|label|target|default|class|decision|y)", c, re.I)]

    def is_binary(series: pd.Series) -> bool:
        vals = series.dropna().unique()
        return len(vals) == 2

    named_binary = [c for c in name_hits if is_binary(df[c])]
    if named_binary:
        return named_binary[0]

    generic_binary = [c for c in df.columns if is_binary(df[c])]
    return generic_binary[-1] if generic_binary else None


def binarize_target(series: pd.Series) -> pd.Series:
    """
    Normalize target to {0,1} using common label patterns.
    Falls back to factorize if too many NaNs after mapping.
    """
    pos_like = re.compile(r"(approve|approved|yes|y|true|t|1|pos|good|accepted)", re.I)
    neg_like = re.compile(r"(reject|rejected|no|n|false|f|0|neg|bad|denied|declined)", re.I)

    if series.dtype.kind in "biu":
        vals = sorted(pd.Series(series.dropna().unique()).tolist())
        if set(vals) <= {0, 1}:
            return series.astype(int)
        if set(vals) <= {1, 2}:
            return (series.astype(int) - 1).clip(0, 1)
        return (series == max(vals)).astype(int)

    mapped = series.astype(str).str.strip().map(
        lambda v: 1 if pos_like.search(v or "") else (0 if neg_like.search(v or "") else np.nan)
    )
    if mapped.isna().mean() <= 0.2:
        return mapped.astype("Int64").fillna(mapped.mode().iloc[0]).astype(int)

    # Fallback: factorize most frequent two classes → map to 0/1
    codes, uniques = pd.factorize(series)
    counts = pd.Series(codes).value_counts().sort_values(ascending=False)
    if len(counts) < 2:
        raise ValueError("Target appears to have a single class; cannot train classifier.")
    top2 = list(counts.index[:2])
    binarized = np.where(pd.Series(codes).isin(top2), codes, top2[0])
    return (pd.Series(binarized) == top2[1]).astype(int)  # ensure two classes mapped to 0/1


def drop_sensitive(X: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    sens = [c for c in X.columns if any(k in c.lower() for k in SENSITIVE_KEYWORDS)]
    return (X.drop(columns=sens), sens) if sens else (X, [])


def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    stratify = y if y.nunique() == 2 else None
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=stratify)


def build_preprocessor(
    X: pd.DataFrame
) -> Tuple[ColumnTransformer, list[str], list[str]]:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    num_tf = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_tf = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True))
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num", num_tf, numeric_cols),
            ("cat", cat_tf, categorical_cols)
        ],
        sparse_threshold=0.3  # prefer sparse matrices when OHE dominates
    )
    return pre, numeric_cols, categorical_cols


def get_feature_names(preprocessor: ColumnTransformer, numeric_cols: list[str], categorical_cols: list[str]) -> list[str]:
    names: list[str] = []
    names.extend(numeric_cols)
    if categorical_cols:
        ohe: OneHotEncoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        names.extend(ohe.get_feature_names_out(categorical_cols).tolist())
    return names
