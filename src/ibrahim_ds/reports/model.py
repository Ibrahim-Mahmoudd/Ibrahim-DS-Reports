"""Cross-validation model quality report."""

from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.model_selection import cross_validate, StratifiedKFold, KFold
from sklearn.metrics import confusion_matrix, get_scorer

from .base import Action, BaseConfig, Report, Section, Warning


@dataclass(frozen=True)
class ModelConfig(BaseConfig):
    folds: int = 5
    overfit_gap_threshold: float = 0.10
    metrics: tuple[str, ...] | None = None


def model_report(
    model: object,
    X: pd.DataFrame,
    y: pd.Series,
    cv: object | None = None,
    metrics: list[str] | None = None,
    X_test: pd.DataFrame | None = None,
    y_test: pd.Series | None = None,
    config: ModelConfig | None = None,
) -> Report:
    cfg = config or ModelConfig()
    if X_test is None and y_test is not None:
        raise ValueError("y_test cannot be supplied without X_test.")
    if X_test is not None and y_test is not None and len(X_test) != len(y_test):
        raise ValueError("X_test and y_test must have the same number of rows.")
    if cfg.folds < 2 or cfg.overfit_gap_threshold < 0:
        raise ValueError("folds must be >= 2 and overfit_gap_threshold must be >= 0.")
    regression = pd.api.types.is_numeric_dtype(y) and y.nunique() > 20
    cv = cv or (KFold(cfg.folds, shuffle=True, random_state=cfg.random_state) if regression else StratifiedKFold(cfg.folds, shuffle=True, random_state=cfg.random_state))
    # Materialize once so caller-supplied split generators can be reused for model and baseline.
    cv = list(cv.split(X, y)) if hasattr(cv, "split") else list(cv)
    metric_names = metrics or cfg.metrics or (["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"] if regression else ["accuracy", "precision_macro", "recall_macro", "f1_macro"])
    metric_names = list(metric_names)
    result = cross_validate(clone(model), X, y, cv=cv, scoring=metric_names, return_train_score=True)
    rows = []
    for metric in metric_names:
        train = result[f"train_{metric}"]
        valid = result[f"test_{metric}"]
        gap = train.mean() - valid.mean()
        rows.append({"Metric": metric, "Train mean": train.mean(), "Validation mean": valid.mean(), "Train std": train.std(), "Validation std": valid.std(), "Gap": gap})

    warnings: list[Warning] = []
    actions: list[Action] = []
    for row in rows:
        if abs(row["Gap"]) >= cfg.overfit_gap_threshold:
            warnings.append(Warning("critical", f"{row['Metric']} train-validation gap is {row['Gap']:.4f}, above {cfg.overfit_gap_threshold:.4f}."))
            actions.append(Action("Regularize or simplify the model.", f"Train-validation gap evidence {row['Gap']:.4f}"))

    sections = [Section("Cross-validation scores", [pd.DataFrame(rows)])]
    start = time.perf_counter()
    fitted = clone(model).fit(X, y)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    prediction = fitted.predict(X if X_test is None else X_test)
    predict_seconds = time.perf_counter() - start
    sections.append(Section("Fit and predict time", [pd.DataFrame({"Phase": ["fit", "predict"], "Seconds": [fit_seconds, predict_seconds]})]))

    if not regression and (X_test is None or y_test is not None):
        truth = y if X_test is None else y_test
        matrix = confusion_matrix(truth, prediction)
        sections.append(Section("In-sample confusion matrix (not holdout)" if X_test is None else "Held-out confusion matrix", [pd.DataFrame(matrix, index=getattr(fitted, "classes_", range(matrix.shape[0])), columns=getattr(fitted, "classes_", range(matrix.shape[1])))]))
    elif not regression:
        warnings.append(Warning("info", "Confusion matrix skipped: X_test was supplied without y_test labels."))
    if X_test is not None:
        sections.append(Section("Test predictions", [pd.DataFrame({"Prediction": prediction}, index=X_test.index)]))
    if X_test is not None and y_test is not None:
        test_rows = []
        for metric in metric_names:
            score = float(get_scorer(metric)(fitted, X_test, y_test))
            test_rows.append({"Metric": metric, "Held-out score": score})
        sections.append(Section("Held-out test metrics", [pd.DataFrame(test_rows)]))

    baseline = DummyRegressor(strategy="mean") if regression else DummyClassifier(strategy="most_frequent")
    baseline_result = cross_validate(clone(baseline), X, y, cv=cv, scoring=metric_names, return_train_score=False)
    baseline_rows = [
        {"Metric": metric, "Validation mean": float(baseline_result[f"test_{metric}"].mean()), "Validation std": float(baseline_result[f"test_{metric}"].std())}
        for metric in metric_names
    ]
    sections.append(Section("Cross-validated dummy baseline", [pd.DataFrame(baseline_rows)]))
    limitations = [
        "Cross-validation estimates are computed on the supplied training data; use a final untouched holdout set for a final performance estimate.",
        "When X_test is supplied without y_test, predictions are shown but no labeled test metrics or confusion matrix can be computed.",
        "Fit and prediction timings are single-run measurements and may vary with hardware and system load.",
    ]
    return Report(summary=pd.DataFrame(rows), sections=sections, warnings=warnings, actions=actions, limitations=limitations)
