import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeRegressor

from ibrahim_ds.reports import (
    dataset_health_report,
    target_report,
    missing_report,
    relationship_report,
    drift_report,
    leakage_report,
    preprocessing_report,
    feature_report,
    model_report,
    error_report,
)


def test_dataset_health_and_target_reports() -> None:
    df = pd.DataFrame({
        "id": [1, 1, 2],
        "value": [1, 1, 3],
        "target": [0, 1, 0],
    })
    health = dataset_health_report(
        df,
        keys=["id"],
        rules=[{"name": "value positive", "column": "value", "type": "range", "min": 2}],
    )
    assert "Data quality" in health.to_markdown()

    target = target_report(df, "target")
    assert "Inferred task" in target.to_markdown()


def test_missing_and_relationship_reports() -> None:
    df = pd.DataFrame({
        "a": [1.0, 2.0, None, 4.0],
        "b": ["x", "x", "y", "y"],
        "c": [10, 11, 12, 13],
    })
    missing = missing_report(df)
    relationships = relationship_report(df)
    assert "Missing by column" in missing.to_markdown()
    assert "Associations" in relationships.to_markdown()


def test_drift_leakage_and_preprocessing_reports() -> None:
    reference = pd.DataFrame({"id": [1, 2, 3, 4], "x": [0, 1, 2, 3], "target": [0, 0, 1, 1]})
    current = pd.DataFrame({"id": [5, 6, 7, 8], "x": [10, 11, 12, 13], "target": [0, 1, 1, 1]})
    drift = drift_report(reference, current, target="target", id_columns=["id"])
    leakage = leakage_report(reference, "target", test=current, id_columns=["id"])
    preprocessing = preprocessing_report(reference, current, target="target")
    assert "Schema and drift" in drift.to_markdown()
    assert "Leakage findings" in leakage.to_markdown()
    assert "Per-column changes" in preprocessing.to_markdown()


def test_feature_model_and_error_reports() -> None:
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"x": np.arange(40, dtype=float), "noise": rng.normal(size=40)})
    y = pd.Series((X["x"] > 20).astype(int), name="target")

    features = feature_report(X, y)
    model = model_report(LogisticRegression(), X, y)
    error = error_report(y, pd.Series([1 if i % 7 == 0 else value for i, value in enumerate(y)]), X)
    assert "Mutual information" in features.to_markdown()
    assert "Cross-validation scores" in model.to_markdown()
    assert "Worst predictions" in error.to_markdown()
