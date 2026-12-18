"""Pairwise association and multicollinearity diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .base import Action, BaseConfig, Report, Section, Warning
from .stats import correlation_ratio, cramers_v
from .types import is_numeric


@dataclass(frozen=True)
class RelationshipConfig(BaseConfig):
    columns: tuple[str, ...] | None = None
    max_pairs: int = 100
    strong_association: float = 0.80


def relationship_report(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    target: str | None = None,
    config: RelationshipConfig | None = None,
) -> Report:
    cfg = config or RelationshipConfig()
    if cfg.max_pairs < 1 or not 0 <= cfg.strong_association <= 1:
        raise ValueError("max_pairs must be >= 1 and strong_association must be in [0, 1].")
    if target is not None and target not in df.columns:
        raise KeyError(f"Target column not found: {target!r}")

    selected = list(columns or cfg.columns or df.columns)
    if target is not None and target not in selected:
        selected.append(target)
    unknown = [column for column in selected if column not in df.columns]
    if unknown:
        raise KeyError(f"Columns not found: {unknown}")
    if len(set(selected)) != len(selected):
        raise ValueError("Selected columns must be unique.")

    pairs: list[dict] = []
    warnings: list[Warning] = [Warning("info", "Association is not causation; pairwise scores do not establish predictive value or leakage.")]
    actions: list[Action] = []
    for i, left in enumerate(selected):
        for right in selected[i + 1:]:
            common = df[[left, right]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(common) < 3:
                continue
            if is_numeric(df[left]) and is_numeric(df[right]):
                if common[left].nunique() < 2 or common[right].nunique() < 2:
                    continue
                pearson = float(common[left].corr(common[right], method="pearson"))
                spearman = float(spearmanr(common[left], common[right]).statistic)
                strength = max(abs(pearson), abs(spearman))
                measure = f"Pearson/Spearman ({pearson:.4f}/{spearman:.4f})"
            elif is_numeric(df[left]) != is_numeric(df[right]):
                numeric = left if is_numeric(df[left]) else right
                category = right if is_numeric(df[left]) else left
                strength = float(correlation_ratio(common[category], common[numeric]))
                measure = "Correlation ratio (eta)"
            else:
                strength = float(cramers_v(common[left], common[right]))
                measure = "Bias-corrected Cramer's V"
            pairs.append({
                "Pair": f"{left} / {right}", "Measure": measure,
                "Value": strength, "Rows": len(common),
                "Includes target": bool(target is not None and target in {left, right}),
            })
            if np.isfinite(strength) and strength >= cfg.strong_association:
                warnings.append(Warning("warn", f"Strong association detected between {left!r} and {right!r} (strength={strength:.3f})."))
                actions.append(Action(f"Investigate the relationship between '{left}' and '{right}'.", f"{measure}; strength={strength:.3f}.", "Strong association may reflect redundancy, a shared cause, or target leakage; it is not proof of any of these."))

            if len(pairs) >= cfg.max_pairs:
                break
        if len(pairs) >= cfg.max_pairs:
            break

    pair_table = pd.DataFrame(pairs)
    if not pair_table.empty:
        pair_table = pair_table.sort_values("Value", ascending=False)

    numeric_columns = [column for column in selected if is_numeric(df[column]) and column != target]
    numeric = df[numeric_columns].replace([np.inf, -np.inf], np.nan)
    numeric = numeric.loc[:, numeric.nunique(dropna=True) > 1]
    vif_rows: list[dict] = []
    if numeric.shape[1] >= 2:
        complete = numeric.dropna()
        if len(complete) <= numeric.shape[1] + 1:
            warnings.append(Warning("info", "VIF skipped: too few complete rows relative to the number of numeric features."))
        elif complete.empty:
            warnings.append(Warning("info", "VIF skipped: no complete numeric rows."))
        else:
            for index, column in enumerate(complete.columns):
                try:
                    vif = float(variance_inflation_factor(complete.to_numpy(dtype=float), index))
                except Exception as exc:
                    vif = np.nan
                    warnings.append(Warning("warn", f"VIF could not be computed for {column!r}: {type(exc).__name__}: {exc}"))
                vif_rows.append({"Column": column, "VIF": vif, "Rows used": len(complete)})
                if np.isfinite(vif) and vif >= 10:
                    warnings.append(Warning("warn", f"{column!r} has VIF {vif:.2f}, indicating substantial linear multicollinearity under this calculation."))
                    actions.append(Action(f"Review the role of '{column}' in the feature set.", f"VIF={vif:.2f}.", "Do not remove a feature based on VIF alone; domain meaning and model family matter."))

    return Report(
        summary=pair_table,
        sections=[
            Section("Pairwise associations", [pair_table]),
            Section("Variance inflation factors", [pd.DataFrame(vif_rows)]),
        ],
        warnings=warnings,
        actions=actions,
        limitations=[
            "Pairwise associations can miss nonlinear or multivariate relationships.",
            "VIF is calculated only on complete rows for non-constant numeric columns; missingness can change the analyzed sample.",
            "Strong association with the target is a screening signal, not proof of leakage or causal influence.",
        ],
    )
