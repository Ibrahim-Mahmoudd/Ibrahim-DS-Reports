"""Distribution drift report using shared categorical support and read-only checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from .base import Action, BaseConfig, Report, Section, Warning
from .stats import psi
from .types import is_numeric


@dataclass(frozen=True)
class DriftConfig(BaseConfig):
    psi_threshold: float = 0.25
    ks_alpha: float = 0.05
    folds: int = 5


def _categorical_psi(reference: pd.Series, current: pd.Series) -> tuple[float, pd.DataFrame]:
    ref = reference.astype("string").fillna("<MISSING>")
    cur = current.astype("string").fillna("<MISSING>")
    categories = sorted(set(ref.unique()) | set(cur.unique()), key=str)
    ref_dist = ref.value_counts(normalize=True).reindex(categories, fill_value=0.0)
    cur_dist = cur.value_counts(normalize=True).reindex(categories, fill_value=0.0)
    eps = 1e-6
    contribution = (cur_dist - ref_dist) * np.log((cur_dist + eps) / (ref_dist + eps))
    table = pd.DataFrame({
        "Category": categories,
        "Reference %": ref_dist.to_numpy(),
        "Current %": cur_dist.to_numpy(),
        "PSI contribution": contribution.to_numpy(),
    })
    return float(contribution.sum()), table


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    target: str | None = None,
    id_columns: list[str] | None = None,
    config: DriftConfig | None = None,
) -> Report:
    cfg = config or DriftConfig()
    if cfg.psi_threshold < 0 or not 0 < cfg.ks_alpha < 1:
        raise ValueError("psi_threshold must be >= 0 and ks_alpha must be between 0 and 1.")
    id_columns = list(id_columns or [])
    unknown_ids = [column for column in id_columns if column not in set(reference.columns) | set(current.columns)]
    if unknown_ids:
        raise KeyError(f"ID columns not found in either dataset: {unknown_ids}")
    if target is not None and target not in reference.columns | current.columns:
        # Set union is required because pandas Index does not support the intended scalar membership expression.
        raise KeyError(f"Target column not found: {target!r}")

    rows: list[dict] = []
    warnings: list[Warning] = []
    actions: list[Action] = []
    sections: list[Section] = []
    all_columns = list(dict.fromkeys([*reference.columns, *current.columns]))
    for column in all_columns:
        if column not in reference.columns or column not in current.columns:
            rows.append({"Column": column, "Check": "schema", "Value": "absent", "Evidence": "column exists in only one dataset"})
            warnings.append(Warning("critical", f"Column '{column}' is absent from one dataset."))
            continue
        ref, cur = reference[column], current[column]
        dtype_changed = str(ref.dtype) != str(cur.dtype)
        missing_ref, missing_cur = float(ref.isna().mean()), float(cur.isna().mean())
        if column in id_columns:
            rows.append({"Column": column, "Check": "identifier", "Value": "excluded", "Evidence": "excluded from distribution drift by caller"})
            continue
        if target is not None and column == target:
            rows.append({"Column": column, "Check": "target", "Value": "reported separately", "Evidence": "target excluded from feature drift"})
            continue
        if is_numeric(ref) and is_numeric(cur):
            ref_values = pd.to_numeric(ref, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            cur_values = pd.to_numeric(cur, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if len(ref_values) and len(cur_values):
                psi_value = float(psi(ref_values, cur_values))
                ks = ks_2samp(ref_values, cur_values)
                rows.append({
                    "Column": column, "Check": "numeric", "PSI": psi_value,
                    "KS statistic": float(ks.statistic), "KS p-value": float(ks.pvalue),
                    "Missing reference": missing_ref, "Missing current": missing_cur,
                    "Dtype changed": dtype_changed,
                })
                if psi_value >= cfg.psi_threshold:
                    warnings.append(Warning("warn", f"{column}: numeric PSI {psi_value:.4f} >= {cfg.psi_threshold:.4f}."))
                    actions.append(Action(f"Investigate the distribution change in '{column}'.", f"PSI={psi_value:.4f}.", "Drift may reflect seasonality, sampling changes, or a real population shift."))
                if ks.pvalue < cfg.ks_alpha:
                    warnings.append(Warning("info", f"{column}: KS test detected a distribution difference (p={ks.pvalue:.4g}); large samples can make small effects significant."))
            else:
                rows.append({"Column": column, "Check": "numeric", "PSI": np.nan, "Evidence": "one side has no finite non-missing values"})
        else:
            psi_value, distribution = _categorical_psi(ref, cur)
            rows.append({
                "Column": column, "Check": "categorical", "PSI": psi_value,
                "Missing reference": missing_ref, "Missing current": missing_cur,
                "New categories": sorted(set(cur.dropna().astype(str)) - set(ref.dropna().astype(str))),
                "Disappeared categories": sorted(set(ref.dropna().astype(str)) - set(cur.dropna().astype(str))),
                "Dtype changed": dtype_changed,
            })
            sections.append(Section(f"Category distribution: {column}", [distribution]))
            if psi_value >= cfg.psi_threshold:
                warnings.append(Warning("warn", f"{column}: categorical PSI {psi_value:.4f} >= {cfg.psi_threshold:.4f}."))
                actions.append(Action(f"Investigate category-frequency changes in '{column}'.", f"PSI={psi_value:.4f}.", "New or rare categories may indicate schema or population changes."))
        if abs(missing_cur - missing_ref) >= 0.01:
            warnings.append(Warning("warn", f"{column}: missingness changed from {missing_ref:.2%} to {missing_cur:.2%}."))

    summary = pd.DataFrame(rows)
    return Report(
        summary=summary,
        sections=[Section("Schema and drift", [summary]), *sections],
        warnings=warnings,
        actions=actions,
        limitations=[
            "Univariate drift does not establish model-performance degradation or identify its cause.",
            "KS and chi-square p-values depend on sample size; interpret effect sizes and context as well.",
            "Identifier columns and the target are excluded from feature-distribution checks when configured.",
        ],
    )
