"""Cross-validation model quality report."""

from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.model_selection import cross_validate, StratifiedKFold, KFold
from sklearn.metrics import confusion_matrix

from .base import Action, BaseConfig, Report, Section, Warning
from .types import infer_task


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
    regression = infer_task(y) == "regression"
    cv = cv or (KFold(cfg.folds, shuffle=True, random_state=cfg.random_state) if regression else StratifiedKFold(cfg.folds, shuffle=True, random_state=cfg.random_state))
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

    if not regression:
        truth = y if y_test is None else y_test
        matrix = confusion_matrix(truth, prediction)
        sections.append(Section("Confusion matrix", [pd.DataFrame(matrix, index=getattr(fitted, "classes_", range(matrix.shape[0])), columns=getattr(fitted, "classes_", range(matrix.shape[1])))]))
    if X_test is not None:
        sections.append(Section("Test predictions", [pd.DataFrame({"Prediction": prediction})]))

    baseline = DummyRegressor(strategy="mean").fit(X, y) if regression else DummyClassifier(strategy="most_frequent").fit(X, y)
    baseline_prediction = baseline.predict(X)
    sections.append(Section("Dummy baseline", [pd.DataFrame({"Baseline": baseline_prediction[:20]})]))
    return Report(summary=pd.DataFrame(rows), sections=sections, warnings=warnings, actions=actions)
