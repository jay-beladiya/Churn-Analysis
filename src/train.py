"""Train and evaluate churn models.

Key v2 fix: SMOTE lives *inside* an imblearn Pipeline, so resampling is
applied only to each training fold / the training split — never before
splitting, and never silently dropped the way v1 dropped it (v1 created
resampled arrays and then trained on the original data).
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, cohen_kappa_score,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import load_data, split_feature_types

SEED = 42

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:  # optional dependency
    HAS_XGB = False


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric, categorical = split_feature_types(X)
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])


def make_models(X: pd.DataFrame) -> dict[str, ImbPipeline]:
    pre = build_preprocessor(X)
    base = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=SEED),
        "lightgbm": lgb.LGBMClassifier(n_estimators=400, random_state=SEED, verbose=-1),
    }
    if HAS_XGB:
        base["xgboost"] = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05,
                                        subsample=0.9, colsample_bytree=0.9,
                                        eval_metric="logloss", random_state=SEED, n_jobs=-1)
    return {name: ImbPipeline([("preprocess", pre), ("smote", SMOTE(random_state=SEED)),
                               ("model", model)])
            for name, model in base.items()}


def evaluate(name: str, pipe: ImbPipeline, X_test, y_test) -> dict:
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "model": name,
        "accuracy": round(float((pred == y_test).mean()), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_test, proba)), 4),
        "recall_churn": round(float(tp / (tp + fn)), 4) if tp + fn else 0.0,
        "precision_churn": round(float(tp / (tp + fp)), 4) if tp + fp else 0.0,
        "cohen_kappa": round(float(cohen_kappa_score(y_test, pred)), 4),
    }


def main() -> None:
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    fitted = {}
    for name, pipe in make_models(X).items():
        cv_scores = cross_validate(pipe, X_train, y_train, cv=cv,
                                   scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"})
        pipe.fit(X_train, y_train)
        row = evaluate(name, pipe, X_test, y_test)
        row["cv_roc_auc"] = round(float(cv_scores["test_roc_auc"].mean()), 4)
        row["cv_pr_auc"] = round(float(cv_scores["test_pr_auc"].mean()), 4)
        rows.append(row)
        fitted[name] = pipe
        print(row)
    results = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
    results.to_csv("outputs/metrics.csv", index=False)
    with open("outputs/metrics.json", "w") as f:
        json.dump(rows, f, indent=2)
    best_name = results.iloc[0]["model"]
    print("best:", best_name)
    np.save("outputs/best_model_name.npy", np.array([best_name]))


if __name__ == "__main__":
    main()
