"""Feature usefulness and stability report."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.base import clone

from .base import Action, BaseConfig, Report, Section, Warning
from .types import is_numeric


@dataclass(frozen=True)
class FeatureConfig(BaseConfig):
    folds: int = 5
    near_constant_ratio: float = 0.95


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
    regression = pd.api.types.is_numeric_dtype(y) and y.nunique() > 20
    estimator = estimator or (RandomForestRegressor(random_state=cfg.random_state, n_estimators=100) if regression else RandomForestClassifier(random_state=cfg.random_state, n_estimators=100))
    cv = cv or (KFold(cfg.folds, shuffle=True, random_state=cfg.random_state) if regression else StratifiedKFold(cfg.folds, shuffle=True, random_state=cfg.random_state))

    variance_rows = [{"Feature": column, "Near constant": float(X[column].dropna().value_counts(normalize=True).max()) >= cfg.near_constant_ratio} for column in X.columns]
    numeric = [column for column in X.columns if is_numeric(X[column])]
    categorical = [column for column in X.columns if column not in numeric]
    transformers = []
    if numeric:
        transformers.append(("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric))
    if categorical:
        transformers.append(("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), categorical))
    pipeline = make_pipeline(ColumnTransformer(transformers), clone(estimator))

    mi: list[dict] = []
    X_numeric = X[numeric].fillna(X[numeric].median()) if numeric else pd.DataFrame(index=X.index)
    if X_numeric.shape[1]:
        discrete = np.zeros(X_numeric.shape[1], dtype=bool)
        scores = mutual_info_regression(X_numeric, y) if regression else mutual_info_classif(X_numeric, y, discrete_features=discrete)
        mi.extend({"Feature": column, "Mutual information": float(score)} for column, score in zip(X_numeric.columns, scores))

    stability: list[dict] = []
    from sklearn.model_selection import cross_validate
    scores = cross_validate(pipeline, X, y, cv=cv, scoring="r2" if regression else "accuracy", return_estimator=True)
    for fold, fitted in enumerate(scores["estimator"]):
        result = permutation_importance(fitted, X, y, n_repeats=3, random_state=cfg.random_state + fold)
        stability.extend({"Fold": fold, "Feature": column, "Importance mean": mean, "Importance std": std}
                         for column, mean, std in zip(X.columns, result.importances_mean, result.importances_std))

    warnings: list[Warning] = []
    actions: list[Action] = []
    for row in variance_rows:
        if row["Near constant"]:
            warnings.append(Warning("warn", f"{row['Feature']} is near constant (>= {cfg.near_constant_ratio:.0%})."))
            actions.append(Action(f"Review removing {row['Feature']}.", "Near-constant feature"))

    summary = pd.DataFrame(mi).sort_values("Mutual information", ascending=False) if mi else pd.DataFrame({"Feature": X.columns, "Mutual information": 0.0})
    return Report(
        summary=summary,
        sections=[
            Section("Variance and near constants", [pd.DataFrame(variance_rows)]),
            Section("Mutual information", [summary]),
            Section("Permutation importance across folds", [pd.DataFrame(stability)]),
        ],
        warnings=warnings,
        actions=actions,
    )
