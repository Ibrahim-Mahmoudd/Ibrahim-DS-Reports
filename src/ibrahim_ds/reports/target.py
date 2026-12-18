"""Target definition and baseline report."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold

from .base import Action, Report, Section, Warning, BaseConfig
from .types import infer_task


@dataclass(frozen=True)
class TargetConfig(BaseConfig):
    folds: int = 5
    small_class_ratio: float = 0.05
    discrete_max_unique: int = 20
    positive_class: object | None = None


def infer_target_task(series: pd.Series, discrete_max_unique: int = 20) -> str:
    """Backward-compatible public wrapper around the shared task inference helper."""
    return infer_task(series, discrete_max_unique=discrete_max_unique)


def target_report(
    df: pd.DataFrame,
    target: str,
    task: str | None = None,
    time_column: str | None = None,
    group_column: str | None = None,
    config: TargetConfig | None = None,
) -> Report:
    cfg = config or TargetConfig()
    if target not in df.columns:
        raise KeyError(f"Target column not found: {target!r}")
    y = df[target]
    inferred = infer_target_task(y, discrete_max_unique=cfg.discrete_max_unique)
    task = task or inferred
    if task not in {"binary", "multiclass", "regression"}:
        raise ValueError("task must be binary, multiclass or regression.")

    warnings: list[Warning] = []
    actions: list[Action] = []
    sections: list[Section] = []
    summary_rows: list[dict] = [{"Metric": "Inferred task", "Value": inferred}, {"Metric": "Used task", "Value": task}]

    if task != "regression":
        counts = y.value_counts(dropna=False)
        if cfg.positive_class is not None:
            if cfg.positive_class not in y.dropna().unique():
                raise ValueError(f"positive_class {cfg.positive_class!r} is not present in target {target!r}.")
            summary_rows.append({"Metric": "Positive class", "Value": str(cfg.positive_class)})
        imbalance = counts.max() / counts.min() if counts.min() else float("inf")
        summary_rows.append({"Metric": "Imbalance ratio", "Value": imbalance})
        class_rows = pd.DataFrame({"Class": counts.index.astype(str), "Count": counts.to_numpy(), "Percent": counts / len(y)})
        if cfg.positive_class is not None:
            class_rows["Positive class"] = class_rows["Class"].eq(str(cfg.positive_class))
        sections.append(Section("Class distribution", [class_rows]))
        observed_counts = y.value_counts()
        min_count = int(observed_counts.min()) if not observed_counts.empty else 0
        if min_count < cfg.folds:
            warnings.append(Warning("critical", f"Smallest class has {min_count} rows, below {cfg.folds}-fold CV requirement."))
            actions.append(Action("Use fewer folds or collect more rows.", f"Smallest class count {min_count}"))
        effective_folds = min(cfg.folds, len(y.dropna()), min_count)
        if effective_folds < 2:
            raise ValueError("At least two observations per class are required for classification baseline cross-validation.")
        cv = StratifiedKFold(effective_folds, shuffle=True, random_state=cfg.random_state)
        valid = y.notna()
        X = np.zeros((int(valid.sum()), 1))
        scores = cross_val_score(DummyClassifier(strategy="most_frequent"), X, y.loc[valid], cv=cv, scoring="accuracy")
        sections.append(Section("Baseline", [pd.DataFrame({"Metric": ["Accuracy"], "Mean": [scores.mean()], "Std": [scores.std()]})]))
    else:
        valid = y.notna()
        numeric = pd.to_numeric(y.loc[valid], errors="coerce")
        skew = float(numeric.skew()) if len(numeric) > 2 else 0.0
        summary_rows.extend([
            {"Metric": "Mean", "Value": numeric.mean()},
            {"Metric": "Median", "Value": numeric.median()},
            {"Metric": "Skew", "Value": skew},
        ])
        if int(valid.sum()) < 2:
            raise ValueError("At least two non-missing target values are required for regression baseline cross-validation.")
        cv = KFold(min(cfg.folds, int(valid.sum())), shuffle=True, random_state=cfg.random_state)
        X = np.zeros((int(valid.sum()), 1))
        scores = cross_val_score(DummyRegressor(strategy="mean"), X, numeric, cv=cv, scoring="neg_mean_absolute_error")
        sections.append(Section("Baseline", [pd.DataFrame({"Metric": ["Mean baseline MAE"], "Mean": [-scores.mean()], "Std": [scores.std()]})]))

    missing = int(y.isna().sum())
    if missing:
        warnings.append(Warning("critical", f"Target has {missing} missing values ({missing / len(y):.2%})."))
        actions.append(Action("Resolve missing targets before fitting.", f"{missing} missing target rows"))

    if time_column:
        if time_column not in df.columns:
            raise KeyError(f"Time column not found: {time_column!r}")
        sections.append(Section("Target over time", [df[[time_column, target]].sort_values(time_column).head(100)]))
    if group_column:
        if group_column not in df.columns:
            raise KeyError(f"Group column not found: {group_column!r}")
        sections.append(Section("Target by group", [df.groupby(group_column, dropna=False)[target].agg(["count", "mean"]).reset_index()]))

    return Report(summary=pd.DataFrame(summary_rows), sections=sections, warnings=warnings, actions=actions)
