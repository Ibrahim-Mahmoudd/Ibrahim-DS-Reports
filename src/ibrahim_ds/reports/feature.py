"""Feature diagnostic report; all importance estimates are fold-held-out."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .base import Action, BaseConfig, Report, Section, Warning
from .types import is_numeric


@dataclass(frozen=True)
class FeatureConfig(BaseConfig):
    folds: int = 5
    near_constant_ratio: float = 0.95
    permutation_repeats: int = 5


def feature_report(
    X: pd.DataFrame,
    y: pd.Series,
    estimator: object | None = None,
    cv: object | None = None,
    config: FeatureConfig | None = None,
) -> Report:
    cfg = config or FeatureConfig()
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of rows.")
    if X.empty or len(X) < 2:
        raise ValueError("X must contain rows and at least one feature.")
    if cfg.folds < 2 or cfg.permutation_repeats < 1:
        raise ValueError("folds must be >= 2 and permutation_repeats must be >= 1.")
    if not 0 < cfg.near_constant_ratio <= 1:
        raise ValueError("near_constant_ratio must be in (0, 1].")
    if y.isna().any():
        raise ValueError("y contains missing values; resolve the target policy before feature analysis.")

    regression = pd.api.types.is_numeric_dtype(y) and y.nunique() > 20
    estimator = estimator or (
        RandomForestRegressor(random_state=cfg.random_state, n_estimators=100)
        if regression else RandomForestClassifier(random_state=cfg.random_state, n_estimators=100)
    )
    cv = cv or (
        KFold(cfg.folds, shuffle=True, random_state=cfg.random_state)
        if regression else StratifiedKFold(cfg.folds, shuffle=True, random_state=cfg.random_state)
    )

    variance_rows = []
    for column in X.columns:
        counts = X[column].value_counts(dropna=False, normalize=True)
        dominant = float(counts.max()) if len(counts) else np.nan
        variance_rows.append({"Feature": column, "Dominant value ratio": dominant, "Near constant": bool(pd.notna(dominant) and dominant >= cfg.near_constant_ratio)})

    numeric = [column for column in X.columns if is_numeric(X[column])]
    categorical = [column for column in X.columns if column not in numeric]
    transformers = []
    if numeric:
        transformers.append(("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric))
    if categorical:
        transformers.append(("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), categorical))
    pipeline = make_pipeline(ColumnTransformer(transformers), clone(estimator))

    # MI is explicitly descriptive/exploratory on the supplied dataset, not a holdout estimate.
    mi_rows: list[dict] = []
    if numeric:
        numeric_frame = X[numeric].replace([np.inf, -np.inf], np.nan)
        numeric_frame = numeric_frame.fillna(numeric_frame.median()).fillna(0)
        discrete = np.zeros(len(numeric), dtype=bool)
        mi_scores = mutual_info_regression(numeric_frame, y, random_state=cfg.random_state) if regression else mutual_info_classif(numeric_frame, y, discrete_features=discrete, random_state=cfg.random_state)
        mi_rows.extend({"Feature": name, "Mutual information": float(score), "Scope": "exploratory; full supplied dataset"} for name, score in zip(numeric, mi_scores))

    stability: list[dict] = []
    splitter = cv.split(X, y) if hasattr(cv, "split") else iter(cv)
    for fold, (train_index, valid_index) in enumerate(splitter):
        if len(valid_index) == 0:
            continue
        fitted = clone(pipeline).fit(X.iloc[train_index], y.iloc[train_index])
        result = permutation_importance(
            fitted, X.iloc[valid_index], y.iloc[valid_index],
            n_repeats=cfg.permutation_repeats,
            random_state=cfg.random_state + fold,
        )
        for name, mean, std in zip(X.columns, result.importances_mean, result.importances_std):
            stability.append({"Fold": fold, "Feature": name, "Importance mean": float(mean), "Importance std": float(std), "Validation rows": len(valid_index)})

    warnings: list[Warning] = []
    actions: list[Action] = []
    for row in variance_rows:
        if row["Near constant"]:
            warnings.append(Warning("warn", f"{row['Feature']} is near constant (dominant value ratio {row['Dominant value ratio']:.2%})."))
            actions.append(Action(f"Review the usefulness of '{row['Feature']}'.", "Near-constant values detected.", "Rare values can still carry domain meaning; do not remove automatically."))

    mi_table = pd.DataFrame(mi_rows, columns=["Feature", "Mutual information", "Scope"])
    if not mi_table.empty:
        mi_table = mi_table.sort_values("Mutual information", ascending=False)
    importance_table = pd.DataFrame(stability)
    return Report(
        summary=mi_table,
        sections=[
            Section("Variance and near constants", [pd.DataFrame(variance_rows)]),
            Section("Mutual information", [mi_table]),
            Section("Permutation importance on validation folds", [importance_table]),
        ],
        warnings=warnings,
        actions=actions,
        limitations=[
            "Mutual information is computed on the full supplied dataset and is exploratory; use a training-only or nested-CV design for unbiased feature selection.",
            "Permutation importance is measured on each validation fold, but correlated features can share or mask importance.",
            "The estimator and scoring behavior determine the meaning of permutation importance.",
        ],
    )
