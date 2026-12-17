"""Dataset trust and validation report."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import pandas as pd

from .base import Action, BaseConfig, Report, Section, Warning
from .types import is_numeric


@dataclass(frozen=True)
class DatasetHealthConfig(BaseConfig):
    health_weights: dict[str, float] | None = None
    sample_size: int = 5


def dataset_health_report(
    df: pd.DataFrame,
    keys: Iterable[str] | None = None,
    rules: Iterable[Callable[[pd.DataFrame], pd.Series] | dict] | None = None,
    config: DatasetHealthConfig | None = None,
) -> Report:
    cfg = config or DatasetHealthConfig()
    key_list = list(keys or [])
    summaries: list[dict] = []
    warnings: list[Warning] = []
    actions: list[Action] = []

    full_duplicates = int(df.duplicated(keep=False).sum())
    partial_duplicates = int(df.duplicated(subset=key_list, keep=False).sum()) if key_list else 0
    summaries.append({"Check": "full duplicate rows", "Count": full_duplicates, "Status": "info"})

    for key in key_list:
        if key not in df.columns:
            raise KeyError(f"Key column not found: {key!r}")
        missing = int(df[key].isna().sum())
        duplicate = int(df.loc[df[key].notna(), key].duplicated(keep=False).sum())
        summaries.append({"Check": f"key '{key}' missing", "Count": missing, "Status": "warning" if missing else "ok"})
        summaries.append({"Check": f"key '{key}' duplicated", "Count": duplicate, "Status": "warning" if duplicate else "ok"})

    for left, right in zip(df.columns, df.columns[1:]):
        if str(left).strip().lower() == str(right).strip().lower():
            summaries.append({"Check": "similar column names", "Count": 1, "Status": "warning"})

    duplicate_content = int(len({tuple(df[c].astype(str)) for c in df.columns}) < len(df.columns))
    summaries.append({"Check": "duplicated column content", "Count": duplicate_content, "Status": "warning" if duplicate_content else "ok"})

    rule_rows: list[dict] = []
    for rule in rules or []:
        if callable(rule):
            broken = rule(df)
            broken = broken if isinstance(broken, pd.Series) else pd.Series(broken)
            count = int(broken.fillna(False).astype(bool).sum())
            rule_rows.append({"Rule": getattr(rule, "__name__", "callable"), "Broken": count, "Percent": count / len(df) if len(df) else 0})
        elif isinstance(rule, dict):
            name = str(rule.get("name", "unnamed"))
            column = rule.get("column")
            if column not in df.columns:
                raise KeyError(f"Rule column not found: {column!r}")
            kind = rule.get("type")
            series = df[column]
            if kind == "range":
                low, high = rule.get("min"), rule.get("max")
                broken = series.isna()
                if low is not None:
                    broken |= series < low
                if high is not None:
                    broken |= series > high
            elif kind == "allowed":
                broken = ~series.isin(rule["values"])
            elif kind == "regex":
                broken = ~series.astype("string").str.fullmatch(str(rule["pattern"]), na=False)
            elif kind == "cross_column":
                left, right = rule["left"], rule["right"]
                broken = df[left] < df[right]
            else:
                raise ValueError(f"Unsupported rule type: {kind!r}")
            count = int(broken.fillna(False).sum())
            rule_rows.append({"Rule": name, "Broken": count, "Percent": count / len(df) if len(df) else 0})

    weights = cfg.health_weights or {"duplicates": 0.2, "keys": 0.25, "rules": 0.55}
    violations = full_duplicates + partial_duplicates + sum(row["Broken"] for row in rule_rows)
    score = max(0.0, 100.0 * (1.0 - violations / max(len(df), 1)))
    score_table = pd.DataFrame([{"Component": k, "Weight": v} for k, v in weights.items()] + [{"Component": "Score", "Weight": score}])

    if full_duplicates:
        warnings.append(Warning("warn", f"{full_duplicates} rows are duplicated (at least two occurrences)."))
        actions.append(Action("Deduplicate only with a justified key.", "Full duplicate rows found"))
    for row in rule_rows:
        if row["Broken"]:
            warnings.append(Warning("critical", f"Rule '{row['Rule']}' failed on {row['Broken']} rows ({row['Percent']:.2%})."))

    sections = [
        Section("Health score", [score_table]),
        Section("Data quality checks", [pd.DataFrame(summaries)]),
    ]
    if rule_rows:
        sections.append(Section("User rules", [pd.DataFrame(rule_rows)]))
    return Report(summary=pd.DataFrame(summaries), sections=sections, warnings=warnings, actions=actions)
