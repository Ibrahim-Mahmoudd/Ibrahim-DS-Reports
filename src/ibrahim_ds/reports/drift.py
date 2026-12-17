"""Distribution drift between reference and current data."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score

from .base import Action, BaseConfig, Report, Section, Warning
from .stats import psi
from .types import is_numeric


@dataclass(frozen=True)
class DriftConfig(BaseConfig):
    psi_threshold: float = 0.25
    ks_alpha: float = 0.05
    folds: int = 5


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    target: str | None = None,
    id_columns: list[str] | None = None,
    config: DriftConfig | None = None,
) -> Report:
    cfg = config or DriftConfig()
    id_columns = id_columns or []
    rows: list[dict] = []
    warnings: list[Warning] = []
    actions: list[Action] = []

    all_columns = list(dict.fromkeys([*reference.columns, *current.columns]))
    for column in all_columns:
        if column not in reference.columns or column not in current.columns:
            rows.append({"Column": column, "Check": "schema", "Value": "missing in one dataset", "Evidence": "column absent"})
            warnings.append(Warning("critical", f"Column '{column}' is absent from one dataset."))
            continue
        ref = reference[column]
        cur = current[column]
        if is_numeric(ref) and is_numeric(cur):
            ref_values = pd.to_numeric(ref, errors="coerce").dropna()
            cur_values = pd.to_numeric(cur, errors="coerce").dropna()
            if ref_values.empty or cur_values.empty:
                continue
            psi_value = psi(ref_values, cur_values)
            ks = ks_2samp(ref_values, cur_values)
            mean_change = cur_values.mean() - ref_values.mean()
            rows.append({"Column": column, "Check": "numeric", "Value": psi_value, "Evidence": f"KS p={ks.pvalue:.4g}; mean change={mean_change:.4g}"})
            if psi_value >= cfg.psi_threshold:
                warnings.append(Warning("critical", f"{column}: PSI {psi_value:.4f} >= {cfg.psi_threshold:.4f}."))
                actions.append(Action(f"Investigate drift in {column}.", f"PSI evidence {psi_value:.4f}"))
        else:
            psi_value = psi(pd.Series(ref.astype(str).factorize()[0]), pd.Series(cur.astype(str).factorize()[0]))
            ref_missing = ref.isna().mean()
            cur_missing = cur.isna().mean()
            rows.append({"Column": column, "Check": "categorical", "Value": psi_value, "Evidence": f"missing {ref_missing:.2%} -> {cur_missing:.2%}"})

    return Report(
        summary=pd.DataFrame(rows),
        sections=[Section("Schema and drift", [pd.DataFrame(rows)])],
        warnings=warnings,
        actions=actions,
    )
