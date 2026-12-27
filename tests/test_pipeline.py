import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import load_data, split_feature_types  # noqa: E402
from train import make_models  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "train.csv"


def test_data_schema():
    X, y = load_data(DATA)
    assert len(X) == len(y) == 4250
    assert set(y.unique()) == {0, 1}
    assert 0.10 < y.mean() < 0.20  # ~14% churn


def test_feature_split():
    X, _ = load_data(DATA)
    numeric, categorical = split_feature_types(X)
    assert set(numeric) | set(categorical) == set(X.columns)
    assert "international_plan" in categorical


def test_pipeline_fits_on_sample():
    X, y = load_data(DATA)
    sample_X, sample_y = X.head(400), y.head(400)
    pipe = make_models(sample_X)["logistic_regression"]
    pipe.fit(sample_X, sample_y)
    proba = pipe.predict_proba(sample_X.head(5))
    assert proba.shape == (5, 2)
    assert ((proba >= 0) & (proba <= 1)).all()
