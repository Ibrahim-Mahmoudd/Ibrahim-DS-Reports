"""Missingness and possible disguised-missing diagnostics (read-only)."""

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
    max_categories_for_test: int = 30


def missing_report(df: pd.DataFrame, target: str | None = None, config: MissingConfig | None = None) -> Report:
    cfg = config or MissingConfig()
    if target is not None and target not in df.columns:
        raise KeyError(f"Target column not found: {target!r}")
    if cfg.top_patterns < 1 or cfg.max_categories_for_test < 2 or not 0 < cfg.alpha < 1:
        raise ValueError("top_patterns must be >= 1, max_categories_for_test >= 2, and alpha in (0, 1).")

    actual_missing = df.isna()
    suspected = pd.DataFrame(False, index=df.index, columns=df.columns)
    for column in df.columns:
        series = df[column]
        if pd.api.types.is_numeric_dtype(series):
            if cfg.sentinel_numbers:
                suspected[column] = series.isin(cfg.sentinel_numbers) & ~actual_missing[column]
        else:
            normalized = series.astype("string").str.strip().str.casefold()
            tokens = {str(value).strip().casefold() for value in cfg.disguised_missing}
            suspected[column] = normalized.isin(tokens).fillna(False) & ~actual_missing[column]

    diagnostic_missing = actual_missing | suspected
    per_column = pd.DataFrame({
        "Column": df.columns,
        "Actual missing": actual_missing.sum().to_numpy(),
        "Suspected disguised missing": suspected.sum().to_numpy(),
        "Diagnostic missing": diagnostic_missing.sum().to_numpy(),
        "Diagnostic missing %": diagnostic_missing.mean().to_numpy(),
    })
    per_row = diagnostic_missing.sum(axis=1)
    pattern_text = diagnostic_missing.astype(int).astype(str).agg("".join, axis=1)
    patterns = pattern_text.value_counts().head(cfg.top_patterns).rename_axis("Missing pattern").reset_index(name="Rows")

    indicator_correlations: list[dict] = []
    indicators = diagnostic_missing.astype(int)
    for i, left in enumerate(df.columns):
        for right in df.columns[i + 1:]:
            corr = indicators[left].corr(indicators[right])
            if pd.notna(corr):
                indicator_correlations.append({"Column A": left, "Column B": right, "Correlation": float(corr)})

    effects: list[dict] = []
    for column in df.columns:
        indicator = diagnostic_missing[column]
        if indicator.nunique() < 2:
            continue
        for other in df.columns:
            if other == column:
                continue
            values = df.loc[~suspected[other], other]
            valid = ~suspected[other]
            table = pd.crosstab(indicator[valid], values[valid])
            if table.shape[0] < 2 or table.shape[1] < 2:
                continue
            if table.shape[1] > cfg.max_categories_for_test:
                effects.append({
                    "Missing in": column, "Compared with": other,
                    "P-value": np.nan, "Status": "skipped: high cardinality",
                    "Categories": table.shape[1],
                })
                continue
            try:
                _, p_value, _, expected = chi2_contingency(table, correction=False)
                status = "low expected counts" if (expected < 5).any() else "tested"
                effects.append({
                    "Missing in": column, "Compared with": other,
                    "P-value": float(p_value), "Status": status,
                    "Categories": table.shape[1],
                })
            except ValueError as exc:
                effects.append({
                    "Missing in": column, "Compared with": other,
                    "P-value": np.nan, "Status": f"skipped: {exc}",
                    "Categories": table.shape[1],
                })

    warnings: list[Warning] = []
    actions: list[Action] = []
    for _, row in per_column.iterrows():
        if row["Diagnostic missing"]:
            warnings.append(Warning("warn", f"{row['Column']}: {int(row['Diagnostic missing'])} diagnostic missing values ({row['Diagnostic missing %']:.2%}); actual missing={int(row['Actual missing'])}, suspected tokens/sentinels={int(row['Suspected disguised missing'])}."))
            actions.append(Action(f"Investigate missingness in '{row['Column']}' and verify whether configured tokens are truly missing.", "Observed NaN values and/or configured sentinel tokens.", "A sentinel such as -1 may be a valid domain value; do not replace it without domain confirmation."))

    sections = [
        Section("Missing by column", [per_column]),
        Section("Missing by row", [pd.DataFrame({"Diagnostic missing count": per_row})]),
        Section("Most common missingness patterns", [patterns]),
        Section("Missing indicator correlations", [pd.DataFrame(indicator_correlations)]),
        Section("Missing dependence evidence", [pd.DataFrame(effects)]),
    ]
    if target is not None:
        target_data = pd.DataFrame({
            "Missing indicator": diagnostic_missing[target].astype(int),
            "Target": df[target],
        })
        if pd.api.types.is_numeric_dtype(target_data["Target"]):
            target_summary = target_data.groupby("Missing indicator", dropna=False)["Target"].agg(["count", "mean", "median", "std"]).reset_index()
        else:
            target_summary = pd.crosstab(target_data["Missing indicator"], target_data["Target"], normalize="index")
        sections.append(Section("Missing versus target", [target_summary]))

    return Report(
        summary=per_column,
        sections=sections,
        warnings=warnings,
        actions=actions,
        limitations=[
            "Sentinel numbers and text tokens are only suspected missing values; the report never replaces them.",
            "Observed data cannot prove that missingness is MAR or MNAR.",
            "Chi-square tests are skipped for high-cardinality variables; low expected cell counts weaken asymptotic p-value reliability.",
            "Multiple pairwise tests are exploratory and are not corrected for multiple comparisons.",
        ],
    )
