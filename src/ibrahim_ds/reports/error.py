"""Prediction-error analysis; caller supplies held-out or out-of-fold predictions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import Action, BaseConfig, Report, Section, Warning


@dataclass(frozen=True)
class ErrorConfig(BaseConfig):
    worst_rows: int = 20
    segment_bins: int = 5
    small_segment: int = 30


def error_report(
    y_true: pd.Series,
    y_pred: pd.Series,
    X: pd.DataFrame,
    y_proba: pd.DataFrame | pd.Series | np.ndarray | None = None,
    segments: list[str] | None = None,
    config: ErrorConfig | None = None,
) -> Report:
    cfg = config or ErrorConfig()
    if len(y_true) != len(y_pred) or len(y_true) != len(X):
        raise ValueError("y_true, y_pred and X must have the same number of rows.")
    if cfg.worst_rows < 1 or cfg.small_segment < 1:
        raise ValueError("worst_rows and small_segment must be positive.")
    if not X.index.equals(y_true.index) or not y_true.index.equals(y_pred.index):
        raise ValueError("X, y_true and y_pred must have identical indices and order.")
    truth, pred = np.asarray(y_true), np.asarray(y_pred)
    regression = pd.api.types.is_numeric_dtype(y_true) and y_true.nunique() > 20
    errors = pd.DataFrame({"y_true": truth, "y_pred": pred}, index=X.index)
    if regression:
        errors["error"] = pred - truth
        errors["absolute_error"] = np.abs(errors["error"])
        errors["error_type"] = np.where(errors["error"] > 0, "overprediction", np.where(errors["error"] < 0, "underprediction", "exact"))
        sort_column, ascending = "absolute_error", False
    else:
        errors["correct"] = truth == pred
        errors["error_type"] = np.where(errors["correct"], "correct", "misclassified")
        sort_column, ascending = "correct", True

    if y_proba is not None:
        probability = np.asarray(y_proba)
        if probability.ndim == 1:
            if len(probability) != len(errors):
                raise ValueError("y_proba must have the same number of rows.")
            if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
                raise ValueError("1D y_proba values must be finite probabilities in [0, 1].")
            if not regression:
                classes = sorted(pd.unique(truth), key=str)
                if len(classes) != 2:
                    raise ValueError("A 1D y_proba array is supported only for binary classification; pass an n_classes probability matrix otherwise.")
                positive_class = classes[-1]
                errors["confidence"] = np.where(pred == positive_class, probability, 1.0 - probability)
            else:
                errors["confidence"] = probability
        elif probability.ndim == 2:
            if probability.shape[0] != len(errors):
                raise ValueError("y_proba must have the same number of rows.")
            if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
                raise ValueError("y_proba values must be finite probabilities in [0, 1].")
            errors["confidence"] = probability.max(axis=1)
        else:
            raise ValueError("y_proba must be a 1D or 2D probability array.")
        if not regression:
            errors["confident error"] = (~errors["correct"]) & (errors["confidence"] >= 0.8)

    combined = X.join(errors)
    segment_rows: list[dict] = []
    for column in segments or []:
        if column not in X.columns:
            raise KeyError(f"Segment column not found: {column!r}")
        for name, group in combined.groupby(column, dropna=False, observed=False):
            metric = float(group["absolute_error"].mean()) if regression else float(group["correct"].mean())
            segment_rows.append({"Segment column": column, "Segment": str(name), "Rows": len(group), "Metric": metric, "Unreliable": len(group) < cfg.small_segment})

    segment_table = pd.DataFrame(segment_rows)
    if not segment_table.empty:
        segment_table = segment_table.sort_values("Metric", ascending=not regression)
    worst = combined.sort_values(sort_column, ascending=ascending).head(cfg.worst_rows)
    if not regression and y_proba is not None and "confident error" in combined:
        confident_errors = combined[combined["confident error"]].sort_values("confidence", ascending=False)
    else:
        confident_errors = combined.iloc[0:0]

    warnings: list[Warning] = []
    for row in segment_rows:
        if row["Unreliable"]:
            warnings.append(Warning("info", f"Segment {row['Segment column']}={row['Segment']} has {row['Rows']} rows; its metric may be unstable."))
    if not regression and errors["correct"].all():
        warnings.append(Warning("info", "No misclassifications were observed in the supplied predictions; this does not establish generalization."))
    actions = [Action("Inspect recurring error patterns and compare them with data collection and prediction-time context.", "Error examples and segment metrics.", "Small or selected evaluation samples may not represent deployment traffic.")]

    summary_rows = [{"Metric": "Rows", "Value": len(errors)}]
    summary_rows.append({"Metric": "Mean absolute error" if regression else "Accuracy", "Value": float(errors["absolute_error"].mean()) if regression else float(errors["correct"].mean())})
    if not regression:
        summary_rows.append({"Metric": "Misclassified rows", "Value": int((~errors["correct"]).sum())})
        if "confident error" in errors:
            summary_rows.append({"Metric": "Confident misclassifications (confidence >= 0.8)", "Value": int(errors["confident error"].sum())})

    return Report(
        summary=pd.DataFrame(summary_rows),
        sections=[
            Section("Worst predictions", [worst]),
            Section("Confident misclassifications", [confident_errors]),
            Section("Segment metrics", [segment_table]),
            Section("Error type counts", [errors["error_type"].value_counts(dropna=False).rename_axis("Error type").reset_index(name="Rows")]),
        ],
        warnings=warnings,
        actions=actions,
        limitations=[
            "This report does not create predictions. The caller must provide held-out or out-of-fold predictions to avoid optimistic error estimates.",
            "For binary classification, a 1D y_proba is interpreted as the probability of the lexicographically last target class; a 2D array uses maximum class probability. Pass rows in the same order as y_true.",
            "Confidence is not automatically calibrated probability of correctness.",
        ],
    )
