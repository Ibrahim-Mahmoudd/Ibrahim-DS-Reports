"""Held-out or cross-validated prediction-error report."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from .base import Action, BaseConfig, Report, Section, Warning
from .types import infer_task


@dataclass(frozen=True)
class ErrorConfig(BaseConfig):
    worst_rows: int = 20
    segment_bins: int = 5
    small_segment: int = 30


def error_report(
    y_true: pd.Series,
    y_pred: pd.Series,
    X: pd.DataFrame,
    y_proba: pd.Series | None = None,
    segments: list[str] | None = None,
    config: ErrorConfig | None = None,
) -> Report:
    cfg = config or ErrorConfig()
    if len(y_true) != len(y_pred) or len(y_true) != len(X):
        raise ValueError("y_true, y_pred and X must have the same number of rows.")
    truth = np.asarray(y_true)
    pred = np.asarray(y_pred)
    regression = infer_task(y_true) == "regression"
    errors = pd.DataFrame({"y_true": truth, "y_pred": pred})
    if regression:
        errors["absolute_error"] = np.abs(truth - pred)
        sort_column = "absolute_error"
    else:
        errors["correct"] = truth == pred
        sort_column = "correct"
    combined = X.reset_index(drop=True).join(errors)

    segment_rows: list[dict] = []
    segment_columns = segments or []
    for column in segment_columns:
        if column not in X.columns:
            raise KeyError(f"Segment column not found: {column!r}")
        grouped = combined.groupby(column, dropna=False)
        for name, group in grouped:
            metric = float(group["absolute_error"].mean()) if regression else float(group["correct"].mean())
            segment_rows.append({"Segment column": column, "Segment": str(name), "Rows": len(group), "Metric": metric, "Unreliable": len(group) < cfg.small_segment})

    if segment_rows:
        segment_table = pd.DataFrame(segment_rows).sort_values("Metric", ascending=not regression)
    else:
        segment_table = pd.DataFrame(columns=["Segment column", "Segment", "Rows", "Metric", "Unreliable"])

    worst = combined.sort_values(sort_column, ascending=regression).head(cfg.worst_rows)
    warnings: list[Warning] = []
    actions: list[Action] = []
    for row in segment_rows:
        if row["Unreliable"]:
            warnings.append(Warning("info", f"Segment {row['Segment column']}={row['Segment']} has only {row['Rows']} rows; evidence is unreliable."))

    return Report(
        summary=pd.DataFrame({"Metric": ["Rows", "Mean absolute error" if regression else "Accuracy"], "Value": [len(errors), float(errors["absolute_error"].mean()) if regression else float(errors["correct"].mean())]}),
        sections=[
            Section("Worst predictions", [worst]),
            Section("Segment metrics", [segment_table]),
        ],
        warnings=warnings,
        actions=actions,
    )
