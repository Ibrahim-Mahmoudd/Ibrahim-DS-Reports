import numpy as np
import pandas as pd
import pytest

from ibrahim_ds.reports import (
    DatasetHealthConfig,
    MissingConfig,
    column_report,
    dataset_health_report,
    drift_report,
    error_report,
    missing_report,
    preprocessing_report,
)


def test_reports_do_not_mutate_input_frames():
    frame = pd.DataFrame({
        "age": [20, -1, 30, 40],
        "city": ["Cairo", "?", "Giza", None],
        "target": [0, 1, 0, 1],
    })
    before = frame.copy(deep=True)

    missing_report(frame, target="target")
    dataset_health_report(frame, keys=["age"])
    column_report(frame, target="target", show=False)
    assert frame.equals(before)


def test_callable_health_rule_cannot_mutate_original_frame():
    frame = pd.DataFrame({"value": [1, 2, 3]})
    before = frame.copy(deep=True)

    def malicious_rule(data):
        data.loc[:, "value"] = 999
        return pd.Series([False, True, False], index=data.index)

    report = dataset_health_report(frame, rules=[malicious_rule])
    assert frame.equals(before)
    assert report.sections


def test_health_weights_are_validated_and_applied():
    frame = pd.DataFrame({"id": [1, 1, 2], "value": [1, 2, 3]})
    report = dataset_health_report(
        frame,
        keys=["id"],
        config=DatasetHealthConfig(health_weights={"duplicates": 0.2, "keys": 0.3, "rules": 0.5}),
    )
    score = report.sections[0].items[0]
    assert "Weighted health score" in score["Component"].values

    with pytest.raises(ValueError):
        dataset_health_report(frame, config=DatasetHealthConfig(health_weights={"duplicates": 1.0}))


def test_missing_report_detects_sentinels_without_replacing_them():
    frame = pd.DataFrame({"value": [1, -999, 3], "category": ["a", "?", "b"]})
    before = frame.copy(deep=True)
    report = missing_report(frame, config=MissingConfig(sentinel_numbers=(-999,), disguised_missing=("?",)))
    summary = report.summary.set_index("Column")
    assert summary.loc["value", "Suspected disguised missing"] == 1
    assert summary.loc["category", "Suspected disguised missing"] == 1
    assert frame.equals(before)


def test_categorical_drift_uses_common_category_support():
    reference = pd.DataFrame({"category": ["A", "A", "B", "B"]})
    current = pd.DataFrame({"category": ["B", "B", "C", "C"]})
    report = drift_report(reference, current)
    row = report.summary.iloc[0]
    assert row["PSI"] > 0.25
    assert "C" in row["New categories"]
    assert "A" in row["Disappeared categories"]


def test_preprocessing_report_aligns_renamed_columns():
    before = pd.DataFrame({"old_name": [1, 2, 3]})
    after = pd.DataFrame({"new_name": [1, 2, 3]})
    report = preprocessing_report(before, after, mapping={"old_name": "new_name"})
    row = report.summary.iloc[0]
    assert row["Column before"] == "old_name"
    assert row["Column after"] == "new_name"
    assert bool(row["Renamed"])


def test_error_report_orders_worst_regression_predictions_first():
    index = list(range(25))
    truth = pd.Series(np.arange(25, dtype=float), index=index)
    predicted = np.arange(25, dtype=float)
    predicted[7] += 100.0
    pred = pd.Series(predicted, index=index)
    X = pd.DataFrame({"group": ["same"] * 25}, index=index)
    report = error_report(truth, pred, X)
    worst = report.sections[0].items[0]
    assert worst.iloc[0]["absolute_error"] == 100.0


def test_column_report_exposes_shared_read_only_interface():
    frame = pd.DataFrame({"value": [1, 2, 3]})
    report = column_report(frame, show=False)
    assert report.summary is not None
    assert isinstance(report.sections, list)
    assert isinstance(report.warnings, list)
    assert isinstance(report.actions, list)
    assert report.limitations
    assert "Read-only diagnostic output" in report.to_markdown()


def test_model_report_skips_labeled_test_metrics_without_y_test():
    from sklearn.linear_model import LogisticRegression
    from ibrahim_ds.reports import model_report

    X = pd.DataFrame({"signal": np.arange(40, dtype=float)})
    y = pd.Series((X["signal"] > 20).astype(int))
    X_test = pd.DataFrame({"signal": [5.0, 25.0]})
    report = model_report(LogisticRegression(), X, y, X_test=X_test)
    assert any("Confusion matrix skipped" in warning.message for warning in report.warnings)
    assert any(section.title == "Test predictions" for section in report.sections)


def test_cross_column_health_rule_is_supported():
    frame = pd.DataFrame({"start": [1, 5, 3], "end": [2, 4, 3]})
    report = dataset_health_report(
        frame,
        rules=[{"name": "start before end", "type": "cross_column", "left": "start", "right": "end"}],
    )
    rule_section = next(section for section in report.sections if section.title == "User rules")
    result = rule_section.items[0].iloc[0]
    assert result["Rule"] == "start before end"
    assert result["Broken"] == 1


def test_numeric_drift_detects_shift_from_constant_reference():
    reference = pd.DataFrame({"measure": [1.0] * 20})
    current = pd.DataFrame({"measure": [10.0] * 20})
    report = drift_report(reference, current)
    assert report.summary.iloc[0]["PSI"] > 0.25


def test_all_report_families_preserve_input_data():
    from sklearn.tree import DecisionTreeClassifier
    from ibrahim_ds.reports import (
        FeatureConfig,
        ModelConfig,
        feature_report,
        leakage_report,
        model_report,
        relationship_report,
        target_report,
    )

    frame = pd.DataFrame({
        "numeric": np.arange(40, dtype=float),
        "category": ["a", "b"] * 20,
        "target": [0, 1] * 20,
    })
    snapshot = frame.copy(deep=True)
    X = frame.drop(columns="target")
    y = frame["target"].copy()
    X_snapshot = X.copy(deep=True)
    y_snapshot = y.copy()

    target_report(frame, "target")
    relationship_report(frame, target="target")
    drift_report(frame.iloc[:20], frame.iloc[20:])
    leakage_report(frame, "target", test=frame.iloc[20:].copy())
    preprocessing_report(frame, frame.copy(deep=True), target="target")
    feature_report(X, y, estimator=DecisionTreeClassifier(random_state=42), config=FeatureConfig(folds=2))
    model_report(DecisionTreeClassifier(random_state=42), X[["numeric"]], y, metrics=["accuracy"], config=ModelConfig(folds=2))
    error_report(y, y.copy(), X)

    assert frame.equals(snapshot)
    assert X.equals(X_snapshot)
    assert y.equals(y_snapshot)


def test_callable_health_rule_cannot_mutate_nested_object_cells():
    frame = pd.DataFrame({"payload": [[1], [2]]})
    before_payload = list(frame.at[0, "payload"])

    def mutate_nested_value(data):
        data.at[0, "payload"].append(999)
        return pd.Series([False, False], index=data.index)

    dataset_health_report(frame, rules=[mutate_nested_value])
    assert frame.at[0, "payload"] == before_payload
