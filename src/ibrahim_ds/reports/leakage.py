"""Leakage and prediction-time information-risk report."""

from __future__ import annotations

from dataclasses import dataclass
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .base import Action, BaseConfig, Report, Section, Warning
from .types import is_numeric, infer_task


@dataclass(frozen=True)
class LeakageConfig(BaseConfig):
    suspicious_name_patterns: tuple[str, ...] = ("target", "leak", "outcome", "future", "post")
    perfect_score: float = 0.98
    folds: int = 5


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
    id_columns = id_columns or []
    y = train[target]
    task = infer_task(y)
    rows: list[dict] = []
    warnings: list[Warning] = []
    actions: list[Action] = []

    suspicious = [column for column in train.columns if any(re.search(pattern, column, re.I) for pattern in cfg.suspicious_name_patterns) and column != target]
    for column in suspicious:
        rows.append({"Check": "suspicious name", "Finding": column, "Evidence": "matches configurable pattern", "Label": "suspicion"})

    feature_columns = [column for column in train.columns if column not in id_columns + [target]]
    numeric = [column for column in feature_columns if is_numeric(train[column])]
    categorical = [column for column in feature_columns if column not in numeric]
    transformers = []
    if numeric:
        transformers.append(("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric))
    if categorical:
        transformers.append(("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), categorical))
    if transformers and task != "unknown":
        X = train.loc[y.notna(), feature_columns]
        y_valid = y.loc[y.notna()]
        model_estimator = DecisionTreeRegressor(random_state=cfg.random_state) if task == "regression" else LogisticRegression(max_iter=1000)
        model = make_pipeline(ColumnTransformer(transformers), model_estimator)
        if task == "regression":
            cv = KFold(cfg.folds, shuffle=True, random_state=cfg.random_state)
            scoring = "r2"
        else:
            cv = StratifiedKFold(cfg.folds, shuffle=True, random_state=cfg.random_state)
            scoring = "accuracy"
        try:
            scores = cross_val_score(model, X, y_valid, cv=cv, scoring=scoring)
            rows.append({"Check": "single-feature / full-model", "Finding": "CV result", "Evidence": f"{scoring} mean={scores.mean():.4f}, std={scores.std():.4f}", "Label": "check"})
        except Exception as error:
            rows.append({"Check": "CV", "Finding": "skipped", "Evidence": str(error), "Label": "skipped"})

    if test is not None:
        overlap = pd.merge(train, test, how="inner")
        overlap_count = len(overlap)
        rows.append({"Check": "train-test duplicate rows", "Finding": overlap_count, "Evidence": f"exact overlap across common columns: {len(set(train.columns) & set(test.columns))}", "Label": "suspicion" if overlap_count else "passed"})

    if group_column and group_column in train.columns and test is not None and group_column in test.columns:
        overlap = set(train[group_column].dropna()) & set(test[group_column].dropna())
        rows.append({"Check": "group overlap", "Finding": len(overlap), "Evidence": "shared groups", "Label": "suspicion" if overlap else "passed"})

    if time_column and time_column in train.columns and test is not None and time_column in test.columns:
        overlap = max(pd.to_numeric(train[time_column], errors="coerce").min(), pd.to_numeric(test[time_column], errors="coerce").min())
        rows.append({"Check": "time overlap", "Finding": overlap, "Evidence": "numeric overlap check", "Label": "check"})

    if suspicious:
        warnings.append(Warning("warn", f"{len(suspicious)} suspicious column names found: {suspicious}."))
        actions.append(Action("Confirm each column exists at prediction time.", "Suspicious names are an evidence lead"))
    return Report(summary=pd.DataFrame(rows), sections=[Section("Leakage findings", [pd.DataFrame(rows)])], warnings=warnings, actions=actions)
