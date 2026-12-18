"""Target definition, class balance, and naive-baseline diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

from .base import Action, BaseConfig, Report, Section, Warning


@dataclass(frozen=True)
class TargetConfig(BaseConfig):
    folds: int = 5
    small_class_ratio: float = 0.05


def infer_target_task(series: pd.Series) -> str:
    values = series.dropna()
    if values.empty:
        return "unknown"
    if pd.api.types.is_numeric_dtype(series) and values.nunique() <= 20 and values.isin([0, 1]).all():
        return "binary"
    if pd.api.types.is_numeric_dtype(series) and values.nunique() <= 20:
        return "multiclass"
    return "regression"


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
    if cfg.folds < 2 or not 0 <= cfg.small_class_ratio <= 1:
        raise ValueError("folds must be >= 2 and small_class_ratio must be in [0, 1].")
    y_all = df[target]
    inferred = infer_target_task(y_all)
    task = task or inferred
    if task not in {"binary", "multiclass", "regression"}:
        raise ValueError("task must be binary, multiclass or regression.")

    warnings: list[Warning] = []
    actions: list[Action] = []
    sections: list[Section] = []
    labeled = y_all.notna()
    y = y_all.loc[labeled]
    summary_rows: list[dict] = [
        {"Metric": "Inferred task", "Value": inferred},
        {"Metric": "Used task", "Value": task},
        {"Metric": "Rows", "Value": len(y_all)},
        {"Metric": "Labeled rows", "Value": len(y)},
        {"Metric": "Missing target", "Value": int((~labeled).sum())},
    ]

    if (~labeled).any():
        warnings.append(Warning("critical", f"Target has {int((~labeled).sum())} missing values ({(~labeled).mean():.2%})."))
        actions.append(Action("Investigate why target labels are missing and define an explicit label policy.", "Missing target rows detected.", "Dropping unlabeled rows may create selection bias if missingness is systematic."))

    if task in {"binary", "multiclass"}:
        counts = y.value_counts(dropna=False)
        if not counts.empty:
            proportions = counts / len(y)
            imbalance = float(counts.max() / counts.min()) if counts.min() else float("inf")
            summary_rows.append({"Metric": "Imbalance ratio", "Value": imbalance})
            class_rows = pd.DataFrame({
                "Class": counts.index.astype(str),
                "Count": counts.to_numpy(),
                "Percent": proportions.to_numpy(),
            })
            sections.append(Section("Class distribution", [class_rows]))
            rare = proportions[proportions < cfg.small_class_ratio]
            if not rare.empty:
                warnings.append(Warning("warn", f"{len(rare)} class(es) are below the configured {cfg.small_class_ratio:.1%} share threshold: {list(rare.index.astype(str))}."))
                actions.append(Action("Review whether the rare classes have enough representative observations for the intended evaluation strategy.", "Low class proportions.", "Resampling or class merging can discard information or distort the real deployment distribution."))

            if len(counts) >= 2 and int(counts.min()) >= 2 and len(y) >= 2:
                folds = min(cfg.folds, int(counts.min()))
                cv = StratifiedKFold(folds, shuffle=True, random_state=cfg.random_state)
                baseline = DummyClassifier(strategy="most_frequent")
                scores = cross_val_score(baseline, np.zeros((len(y), 1)), y, cv=cv, scoring="accuracy")
                sections.append(Section("Naive majority-class baseline", [pd.DataFrame({
                    "Metric": ["Accuracy"], "Mean": [float(scores.mean())], "Std": [float(scores.std())], "Folds": [folds],
                })]))
            else:
                warnings.append(Warning("warn", "Baseline cross-validation skipped: at least two classes with at least two observations each are required."))
        else:
            warnings.append(Warning("critical", "No labeled target values are available."))
    else:
        numeric = pd.to_numeric(y, errors="coerce").dropna()
        if len(numeric):
            summary_rows.extend([
                {"Metric": "Mean", "Value": float(numeric.mean())},
                {"Metric": "Median", "Value": float(numeric.median())},
                {"Metric": "Standard deviation", "Value": float(numeric.std())},
                {"Metric": "Skew", "Value": float(numeric.skew()) if len(numeric) > 2 else np.nan},
            ])
        if len(numeric) >= 2:
            folds = min(cfg.folds, len(numeric))
            cv = KFold(folds, shuffle=True, random_state=cfg.random_state)
            scores = cross_val_score(DummyRegressor(strategy="mean"), np.zeros((len(numeric), 1)), numeric, cv=cv, scoring="neg_mean_absolute_error")
            sections.append(Section("Naive mean baseline", [pd.DataFrame({
                "Metric": ["Mean absolute error"], "Mean": [-float(scores.mean())], "Std": [float(scores.std())], "Folds": [folds],
            })]))
        else:
            warnings.append(Warning("warn", "Regression baseline skipped: fewer than two valid numeric target values."))

    if time_column is not None:
        if time_column not in df.columns:
            raise KeyError(f"Time column not found: {time_column!r}")
        time_summary = df[[time_column, target]].sort_values(time_column, na_position="last")
        sections.append(Section("Target ordered by time (sample)", [time_summary.head(100)]))
        if time_summary[time_column].nunique(dropna=True) < 2:
            warnings.append(Warning("info", "Time column has fewer than two distinct non-missing values; temporal trend analysis is limited."))

    if group_column is not None:
        if group_column not in df.columns:
            raise KeyError(f"Group column not found: {group_column!r}")
        if task in {"binary", "multiclass"}:
            group_summary = pd.crosstab(df[group_column], df[target], normalize="index", dropna=False).reset_index()
        else:
            group_summary = df.groupby(group_column, dropna=False)[target].agg(["count", "mean", "median", "std"]).reset_index()
        sections.append(Section("Target by group", [group_summary]))

    return Report(
        summary=pd.DataFrame(summary_rows),
        sections=sections,
        warnings=warnings,
        actions=actions,
        limitations=[
            "Task inference is heuristic; the intended business question determines whether a numeric target is classification or regression.",
            "The naive baseline is a reference point, not a model-selection decision.",
            "Random cross-validation does not respect temporal or group structure unless the caller supplies a suitable split strategy.",
            "Target missingness and class imbalance require domain context; the report does not resample, relabel, or remove rows.",
        ],
    )
