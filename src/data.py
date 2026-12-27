"""Data loading for the churn dataset (repo-root train.csv)."""
from pathlib import Path

import pandas as pd

TARGET = "churn"
DROP_COLS = ["state"]  # high-cardinality identifier-like column, no signal kept in v1 either


def load_data(path: str | Path = "train.csv") -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    df[TARGET] = (df[TARGET].astype(str).str.strip().str.lower() == "yes").astype(int)
    X = df.drop(columns=[TARGET] + [c for c in DROP_COLS if c in df.columns])
    y = df[TARGET]
    return X, y


def split_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return numeric, categorical
