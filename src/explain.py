"""SHAP explanations and threshold / business-value analysis for the best model."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

from data import load_data
from train import SEED, make_models


def main() -> None:
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y)
    metrics = pd.read_csv("outputs/metrics.csv")
    best = metrics.iloc[0]["model"]
    pipe = make_models(X)[best]
    pipe.fit(X_train, y_train)

    # SHAP on the transformed feature space
    Xt = pipe.named_steps["preprocess"].transform(X_test)
    feature_names = pipe.named_steps["preprocess"].get_feature_names_out()
    explainer = shap.TreeExplainer(pipe.named_steps["model"]) \
        if best in ("random_forest", "lightgbm", "xgboost") else shap.Explainer(pipe.named_steps["model"], Xt)
    values = explainer.shap_values(Xt)
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    mean_abs = np.abs(values).mean(axis=0)
    shap_table = (pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
                  .sort_values("mean_abs_shap", ascending=False))
    shap_table.to_csv("outputs/shap_importance.csv", index=False)
    plt.figure(figsize=(8, 5))
    top = shap_table.head(12).iloc[::-1]
    plt.barh(top["feature"], top["mean_abs_shap"])
    plt.xlabel("Mean |SHAP value|")
    plt.title(f"Top churn drivers — {best}")
    plt.tight_layout()
    plt.savefig("outputs/shap_summary.png", dpi=150)
    print(shap_table.head(10).to_string(index=False))

    # Threshold sweep + simple expected-value model for a retention offer.
    # Assumptions (documented in README): offer cost $20 per targeted customer,
    # save rate 30% of targeted true churners, retained customer value $300.
    proba = pipe.predict_proba(X_test)[:, 1]
    rows = []
    for t in np.arange(0.1, 0.91, 0.05):
        targeted = proba >= t
        tp = int(((y_test == 1) & targeted).sum())
        n_target = int(targeted.sum())
        value = tp * 0.30 * 300 - n_target * 20
        rows.append({"threshold": round(float(t), 2), "targeted": n_target,
                     "churners_caught": tp,
                     "recall": round(tp / int((y_test == 1).sum()), 4),
                     "expected_value_usd": round(float(value), 2)})
    sweep = pd.DataFrame(rows)
    sweep.to_csv("outputs/threshold_sweep.csv", index=False)
    best_row = sweep.loc[sweep["expected_value_usd"].idxmax()]
    print(sweep.to_string(index=False))
    with open("outputs/business_summary.json", "w") as f:
        json.dump({"best_model": best, "best_threshold_row": best_row.to_dict()}, f, indent=2)


if __name__ == "__main__":
    main()
