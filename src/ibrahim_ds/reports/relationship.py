"""Pairwise association and redundancy report."""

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
    selected = list(columns or cfg.columns or df.columns)
    unknown = [column for column in selected if column not in df.columns]
    if unknown:
        raise KeyError(f"Columns not found: {unknown}")
    pairs: list[dict] = []
    for i, left in enumerate(selected):
        for right in selected[i + 1:]:
            left_values, right_values = df[left].dropna(), df[right].dropna()
            common = df[[left, right]].dropna()
            if common.empty:
                continue
            if is_numeric(df[left]) and is_numeric(df[right]):
                pearson = float(common[left].corr(common[right], method="pearson"))
                spearman = float(spearmanr(common[left], common[right]).statistic)
                strength = max(abs(pearson), abs(spearman))
                measure = f"Pearson/Spearman ({pearson:.4f}/{spearman:.4f})"
            elif is_numeric(df[left]) != is_numeric(df[right]):
                numeric = left if is_numeric(df[left]) else right
                category = right if is_numeric(df[left]) else left
                strength = correlation_ratio(df[category], df[numeric])
                measure = "Correlation ratio"
            else:
                strength = cramers_v(common[left], common[right])
                measure = "Bias-corrected Cramer's V"
            pairs.append({"Pair": f"{left} / {right}", "Measure": measure, "Value": strength, "Rows": len(common)})
            if len(pairs) >= cfg.max_pairs:
                break
        if len(pairs) >= cfg.max_pairs:
            break
    pair_table = pd.DataFrame(pairs).sort_values("Value", ascending=False) if pairs else pd.DataFrame(columns=["Pair", "Measure", "Value", "Rows"])

    numeric = df[selected].select_dtypes(include=[np.number]).dropna(axis=1)
    vif_rows: list[dict] = []
    if numeric.shape[1] >= 2 and not numeric.empty:
        for index, column in enumerate(numeric.columns):
            try:
                vif = float(variance_inflation_factor(numeric.to_numpy(dtype=float), index))
            except (ValueError, np.linalg.LinAlgError):
                vif = float("inf")
            vif_rows.append({"Column": column, "VIF": vif})

    warnings = [
        Warning("info", "Association is not causation."),
    ]
    actions: list[Action] = []
    for row in vif_rows:
        if row["VIF"] >= 10:
            warnings.append(Warning("warn", f"{row['Column']} has VIF {row['VIF']:.2f}, indicating strong collinearity."))
            actions.append(Action(f"Review or remove {row['Column']}.", f"VIF >= 10"))
    if target and target in df.columns:
        warnings.append(Warning("info", "Target column associations are descriptive; fitting was not performed."))

    return Report(
        summary=pair_table,
        sections=[
            Section("Associations", [pair_table]),
            Section("VIF", [pd.DataFrame(vif_rows)]),
        ],
        warnings=warnings,
        actions=actions,
    )
