"""Prediction-time information and leakage-risk diagnostics (read-only)."""

from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .base import Action, BaseConfig, Report, Section, Warning
from .types import is_numeric


@dataclass(frozen=True)
class LeakageConfig(BaseConfig):
    suspicious_name_patterns: tuple[str, ...] = ("target", "leak", "outcome", "future", "post")
    perfect_score: float = 0.98
    folds: int = 5


def _score_single_feature(frame: pd.DataFrame, y: pd.Series, column: str, regression: bool, folds: int, random_state: int) -> tuple[float, float]:
    numeric = is_numeric(frame[column])
    transformer = (
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), [column])
        if numeric else
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), [column])
    )
    preprocess = ColumnTransformer([transformer])
    estimator = LogisticRegression(max_iter=1000) if not regression else __import__("sklearn.linear_model", fromlist=["Ridge"]).Ridge()
    pipeline = make_pipeline(preprocess, estimator)
    splitter = KFold(folds, shuffle=True, random_state=random_state) if regression else StratifiedKFold(folds, shuffle=True, random_state=random_state)
    scoring = "r2" if regression else "accuracy"
    scores = cross_val_score(pipeline, frame[[column]], y, cv=splitter, scoring=scoring, error_score="raise")
    return float(scores.mean()), float(scores.std())


def leakage_report(
    train: pd.DataFrame,
    target: str,
    test: pd.DataFrame | None = None,
    time_column: str | None = None,
    group_column: str | None = None,
    id_columns: list[str] | None = None,
    config: LeakageConfig | None = None,
) -> Report:
    cfg = config or LeakageConfig()
    if target not in train.columns:
        raise KeyError(f"Target column not found: {target!r}")
    if cfg.folds < 2 or not 0 < cfg.perfect_score <= 1:
        raise ValueError("folds must be >= 2 and perfect_score must be in (0, 1].")
    id_columns = list(id_columns or [])
    unknown_ids = [column for column in id_columns if column not in train.columns]
    if unknown_ids:
        raise KeyError(f"ID columns not found in train: {unknown_ids}")
    if time_column is not None and time_column not in train.columns:
        raise KeyError(f"Time column not found in train: {time_column!r}")
    if group_column is not None and group_column not in train.columns:
        raise KeyError(f"Group column not found in train: {group_column!r}")

    labeled = train[target].notna()
    y = train.loc[labeled, target]
    feature_columns = [column for column in train.columns if column not in set(id_columns + [target])]
    regression = pd.api.types.is_numeric_dtype(y) and y.nunique() > 20
    rows: list[dict] = []
    warnings: list[Warning] = []
    actions: list[Action] = []

    suspicious = [
        column for column in feature_columns
        if any(re.search(pattern, str(column), re.I) for pattern in cfg.suspicious_name_patterns)
    ]
    for column in suspicious:
        rows.append({"Check": "suspicious name", "Finding": column, "Evidence": "matches configurable name pattern", "Label": "suspicion"})

    if y.empty:
        warnings.append(Warning("critical", "No non-missing target labels are available; predictive leakage screening was skipped."))
    elif len(y) < cfg.folds:
        warnings.append(Warning("warn", f"Only {len(y)} labeled rows are available; fewer than configured {cfg.folds} folds."))
    elif not regression and y.value_counts().min() < cfg.folds:
        warnings.append(Warning("warn", "The smallest target class has fewer rows than configured folds; cross-validation leakage screening was skipped."))
    else:
        X = train.loc[labeled, feature_columns]
        for column in feature_columns:
            try:
                mean, std = _score_single_feature(X, y, column, regression, cfg.folds, cfg.random_state)
                metric = "R2" if regression else "accuracy"
                rows.append({"Check": "single-feature predictive signal", "Finding": column, "Evidence": f"{metric} mean={mean:.4f}, std={std:.4f}", "Label": "high-signal review" if mean >= cfg.perfect_score else "screened"})
                if mean >= cfg.perfect_score:
                    warnings.append(Warning("warn", f"Feature '{column}' alone achieved {metric}={mean:.4f}; investigate prediction-time availability and target construction."))
                    actions.append(Action(f"Investigate whether '{column}' is available at the actual prediction time.", f"Single-feature CV {metric}={mean:.4f}.", "High predictive signal is not proof of leakage; the feature may be genuinely informative."))
            except Exception as exc:
                rows.append({"Check": "single-feature predictive signal", "Finding": column, "Evidence": f"skipped: {type(exc).__name__}: {exc}", "Label": "skipped"})

    if test is not None:
        shared_features = [column for column in feature_columns if column in test.columns]
        if shared_features:
            left = train[shared_features].copy()
            right = test[shared_features].copy()
            try:
                overlap = left.merge(right.drop_duplicates(), how="inner").drop_duplicates()
                overlap_count = len(overlap)
                rows.append({"Check": "train-test feature-row overlap", "Finding": overlap_count, "Evidence": f"exact matches across {len(shared_features)} shared feature columns", "Label": "suspicion" if overlap_count else "passed"})
                if overlap_count:
                    warnings.append(Warning("warn", f"{overlap_count} distinct feature rows appear in both train and test."))
            except (TypeError, ValueError) as exc:
                rows.append({"Check": "train-test feature-row overlap", "Finding": "skipped", "Evidence": str(exc), "Label": "skipped"})
        else:
            rows.append({"Check": "train-test feature-row overlap", "Finding": "skipped", "Evidence": "no shared feature columns", "Label": "skipped"})

        if group_column is not None and group_column in test.columns:
            shared_groups = set(train[group_column].dropna()) & set(test[group_column].dropna())
            rows.append({"Check": "group overlap", "Finding": len(shared_groups), "Evidence": "shared group identifiers", "Label": "suspicion" if shared_groups else "passed"})
            if shared_groups:
                warnings.append(Warning("warn", f"{len(shared_groups)} groups occur in both train and test; whether this is leakage depends on the deployment split design."))

        if time_column is not None and time_column in test.columns:
            train_time = pd.to_datetime(train[time_column], errors="coerce")
            test_time = pd.to_datetime(test[time_column], errors="coerce")
            train_min, train_max = train_time.min(), train_time.max()
            test_min, test_max = test_time.min(), test_time.max()
            overlaps = pd.notna(train_min) and pd.notna(test_min) and max(train_min, test_min) <= min(train_max, test_max)
            rows.append({"Check": "time range overlap", "Finding": bool(overlaps), "Evidence": f"train=[{train_min}, {train_max}], test=[{test_min}, {test_max}]", "Label": "suspicion" if overlaps else "check"})
            if overlaps:
                warnings.append(Warning("warn", "Train and test time ranges overlap; verify that the split matches the intended forecasting or deployment scenario."))

    if suspicious:
        warnings.append(Warning("warn", f"{len(suspicious)} feature names match suspicious-name patterns: {suspicious}."))
        actions.append(Action("Review whether each flagged field is genuinely available when predictions are made.", "Name-based heuristic.", "Names can be misleading; inspect data lineage and event timestamps."))
    if train[target].isna().any():
        warnings.append(Warning("info", f"{int(train[target].isna().sum())} rows have missing target labels and were excluded from predictive screening."))

    return Report(
        summary=pd.DataFrame(rows),
        sections=[Section("Leakage and prediction-time findings", [pd.DataFrame(rows)])],
        warnings=warnings,
        actions=actions,
        limitations=[
            "High single-feature predictive performance is a review signal, not proof of leakage.",
            "A model-based screen can miss leakage and can also flag legitimate strong predictors.",
            "Group and time overlap must be interpreted against the real deployment and sampling design.",
            "The report does not infer whether a feature is available at prediction time; that requires domain and data-lineage knowledge.",
        ],
    )
