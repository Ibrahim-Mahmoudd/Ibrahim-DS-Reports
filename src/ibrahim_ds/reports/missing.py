"""Missing-data mechanism and imputation-risk report."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from .base import Action, BaseConfig, Report, Section, Warning


@dataclass(frozen=True)
class MissingConfig(BaseConfig):
    sentinel_numbers: tuple[float, ...] = (-1, -99, -999, -9999)
    disguised_missing: tuple[str, ...] = ("", "?", "na", "n/a", "null", "none")
    alpha: float = 0.05
    top_patterns: int = 10


def missing_report(df: pd.DataFrame, target: str | None = None, config: MissingConfig | None = None) -> Report:
    cfg = config or MissingConfig()
    if target is not None and target not in df.columns:
        raise KeyError(f"Target column not found: {target!r}")
    missing = df.isna()
    per_column = pd.DataFrame({
        "Column": df.columns,
        "Missing": missing.sum().to_numpy(),
        "Missing %": missing.mean().to_numpy(),
    })
    per_row = missing.sum(axis=1)
    patterns = pd.DataFrame({
        "Missing pattern": missing.astype(int).astype(str).agg("".join, axis=1),
        "Count": per_row,
    }).value_counts().reset_index().head(cfg.top_patterns)

    indicator_correlations: list[dict] = []
    indicators = missing.astype(int)
    for left in df.columns:
        for right in df.columns:
            if left < right:
                valid = indicators[[left, right]].dropna()
                corr = valid[left].corr(valid[right])
                if pd.notna(corr):
                    indicator_correlations.append({"Column A": left, "Column B": right, "Correlation": corr})

    effects: list[dict] = []
    p_values: list[float] = []
    for column in df.columns:
        indicator = missing[column]
        if not indicator.any():
            continue
        for other in df.columns:
            if other == column:
                continue
            table = pd.crosstab(indicator, df[other])
            if table.shape[0] > 1 and table.shape[1] > 1:
                _, p_value, _, _ = chi2_contingency(table, correction=False)
                p_values.append(float(p_value))
                effects.append({"Missing in": column, "Compared with": other, "P-value": float(p_value)})

    warnings: list[Warning] = []
    actions: list[Action] = []
    for row in per_column.itertuples(index=False):
        if row[2]:
            warnings.append(Warning("warn", f"{row.Column}: {row.Missing} missing ({row[2] / len(df):.2%})."))
            actions.append(Action(f"Consider imputation for {row.Column}.", "Missingness may affect modeling"))
    actions.append(Action("MNAR cannot be proven from observed data.", "Only observed evidence can be assessed"))

    sections = [
        Section("Missing by column", [per_column]),
        Section("Missing by row", [pd.DataFrame({"Missing count": per_row})]),
        Section("Most common patterns", [patterns]),
        Section("Missing indicator correlations", [pd.DataFrame(indicator_correlations)]),
        Section("Missing dependence evidence", [pd.DataFrame(effects)]),
    ]
    if target is not None:
        target_table = pd.DataFrame({
            "Indicator": missing[target].astype(int),
            "Target": df[target],
        })
        sections.append(Section("Missing versus target", [target_table.corr(numeric_only=True)]))
    return Report(summary=per_column, sections=sections, warnings=warnings, actions=actions)
