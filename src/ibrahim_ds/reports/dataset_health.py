"""Read-only dataset integrity and domain-rule diagnostic report."""

from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
from copy import deepcopy
from typing import Callable, Iterable

import pandas as pd
from pandas.api.types import is_object_dtype

from .base import Action, BaseConfig, Report, Section, Warning


@dataclass(frozen=True)
class DatasetHealthConfig(BaseConfig):
    health_weights: dict[str, float] | None = None
    sample_size: int = 5


def _validate_weights(weights: dict[str, float]) -> dict[str, float]:
    required = {"duplicates", "keys", "rules"}
    if set(weights) != required:
        raise ValueError(f"health_weights must contain exactly {sorted(required)}.")
    if any(value < 0 for value in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError("health_weights must be non-negative and have a positive total.")
    total = sum(weights.values())
    return {key: value / total for key, value in weights.items()}


def dataset_health_report(
    df: pd.DataFrame,
    keys: Iterable[str] | None = None,
    rules: Iterable[Callable[[pd.DataFrame], pd.Series] | dict] | None = None,
    config: DatasetHealthConfig | None = None,
) -> Report:
    cfg = config or DatasetHealthConfig()
    key_list = list(keys or [])
    unknown_keys = [key for key in key_list if key not in df.columns]
    if unknown_keys:
        raise KeyError(f"Key columns not found: {unknown_keys}")
    if len(set(key_list)) != len(key_list):
        raise ValueError("Key columns must be unique.")
    if cfg.sample_size < 0:
        raise ValueError("sample_size must be >= 0.")

    summaries: list[dict] = []
    warnings: list[Warning] = []
    actions: list[Action] = []
    n_rows = len(df)

    full_duplicate_mask = df.duplicated(keep=False)
    full_duplicates = int(full_duplicate_mask.sum())
    key_duplicate_mask = df.duplicated(subset=key_list, keep=False) if key_list else pd.Series(False, index=df.index)
    key_duplicates = int(key_duplicate_mask.sum()) if key_list else 0
    summaries.append({"Check": "full duplicate rows", "Count": full_duplicates, "Status": "warning" if full_duplicates else "ok"})
    if key_list:
        summaries.append({"Check": "duplicate key rows", "Count": key_duplicates, "Status": "warning" if key_duplicates else "ok"})
        for key in key_list:
            missing_count = int(df[key].isna().sum())
            duplicate_count = int(df.loc[df[key].notna(), key].duplicated(keep=False).sum())
            summaries.extend([
                {"Check": f"key '{key}' missing", "Count": missing_count, "Status": "warning" if missing_count else "ok"},
                {"Check": f"key '{key}' duplicated", "Count": duplicate_count, "Status": "warning" if duplicate_count else "ok"},
            ])

    normalized_names = [str(column).strip().casefold() for column in df.columns]
    duplicate_names = [name for name, count in Counter(normalized_names).items() if count > 1]
    summaries.append({"Check": "duplicate normalized column names", "Count": len(duplicate_names), "Status": "warning" if duplicate_names else "ok"})

    duplicate_content_names: list[str] = []
    for i, left in enumerate(df.columns):
        for right in df.columns[i + 1:]:
            try:
                if df[left].reset_index(drop=True).equals(df[right].reset_index(drop=True)):
                    duplicate_content_names.append(f"{left} / {right}")
            except (TypeError, ValueError):
                continue
    summaries.append({"Check": "duplicate column content pairs", "Count": len(duplicate_content_names), "Status": "warning" if duplicate_content_names else "ok"})

    rule_rows: list[dict] = []
    for rule in rules or []:
        if callable(rule):
            safe_frame = df.copy(deep=True)
            # pandas deep copies the arrays, but not nested Python objects in object cells.
            for column in df.columns:
                if is_object_dtype(df[column].dtype):
                    safe_frame[column] = df[column].map(deepcopy)
            result = rule(safe_frame)
            if isinstance(result, pd.Series) and not result.index.equals(df.index):
                raise ValueError(f"Rule {getattr(rule, '__name__', 'callable')!r} returned a Series with a different index.")
            broken = result if isinstance(result, pd.Series) else pd.Series(result, index=df.index)
            if len(broken) != n_rows:
                raise ValueError("A callable rule must return one boolean result per input row.")
            broken = broken.fillna(False).astype(bool)
            name = getattr(rule, "__name__", "callable")
        elif isinstance(rule, dict):
            name = str(rule.get("name", "unnamed"))
            kind = rule.get("type")
            if kind == "cross_column":
                left, right = rule.get("left"), rule.get("right")
                missing_columns = [column for column in (left, right) if column not in df.columns]
                if missing_columns:
                    raise KeyError(f"Rule {name!r} references missing columns: {missing_columns}")
                broken = df[left] < df[right]
            else:
                column = rule.get("column")
                if column not in df.columns:
                    raise KeyError(f"Rule {name!r} references missing column: {column!r}")
                series = df[column]
                if kind == "range":
                    broken = series.isna()
                    low, high = rule.get("min"), rule.get("max")
                    if low is not None:
                        broken = broken | (series < low)
                    if high is not None:
                        broken = broken | (series > high)
                elif kind == "allowed":
                    if "values" not in rule:
                        raise ValueError(f"Rule {name!r} requires 'values'.")
                    broken = ~series.isin(rule["values"])
                elif kind == "regex":
                    if "pattern" not in rule:
                        raise ValueError(f"Rule {name!r} requires 'pattern'.")
                    broken = ~series.astype("string").str.fullmatch(str(rule["pattern"]), na=False)
                else:
                    raise ValueError(f"Unsupported rule type: {kind!r}")
            broken = broken.fillna(False).astype(bool)
        else:
            raise TypeError("Each rule must be a callable or a rule dictionary.")

        count = int(broken.sum())
        rule_rows.append({
            "Rule": name,
            "Broken": count,
            "Percent": count / n_rows if n_rows else 0.0,
            "Sample indices": list(df.index[broken][:cfg.sample_size]),
        })

    weights = _validate_weights(cfg.health_weights or {"duplicates": 0.2, "keys": 0.25, "rules": 0.55})
    duplicate_rate = full_duplicates / n_rows if n_rows else 0.0
    key_rate = key_duplicates / n_rows if n_rows and key_list else 0.0
    rule_total = sum(row["Broken"] for row in rule_rows)
    rule_rate = rule_total / max(n_rows * max(len(rule_rows), 1), 1) if rule_rows else 0.0
    component_rates = {"duplicates": duplicate_rate, "keys": key_rate, "rules": rule_rate}
    score = max(0.0, min(100.0, 100.0 * (1.0 - sum(weights[k] * component_rates[k] for k in weights))))
    score_table = pd.DataFrame([
        {"Component": key, "Weight": weight, "Violation rate": component_rates[key]}
        for key, weight in weights.items()
    ] + [{"Component": "Weighted health score", "Weight": 1.0, "Violation rate": 1.0 - score / 100.0}])

    if full_duplicates:
        warnings.append(Warning("warn", f"{full_duplicates} rows belong to full-row duplicate groups."))
        actions.append(Action("Review duplicate rows and the intended row grain before deciding whether any are redundant.", "Full-row duplicate groups detected.", "Removing valid repeated observations can bias analysis."))
    if key_duplicates:
        warnings.append(Warning("critical", f"{key_duplicates} rows belong to duplicate-key groups for {key_list}."))
    if duplicate_names:
        warnings.append(Warning("warn", f"Column names collide after trimming and case normalization: {duplicate_names}."))
    if duplicate_content_names:
        warnings.append(Warning("info", f"Columns with identical values were detected: {duplicate_content_names[:cfg.sample_size]}."))
    for row in rule_rows:
        if row["Broken"]:
            warnings.append(Warning("critical", f"Rule '{row['Rule']}' failed on {row['Broken']} rows ({row['Percent']:.2%})."))
            actions.append(Action(f"Investigate violations of rule '{row['Rule']}'.", f"{row['Broken']} failing rows.", "A domain rule may be incomplete or context-dependent."))

    sections = [
        Section("Health score", [score_table, f"Weighted diagnostic score: {score:.2f}/100. This is a heuristic, not a probability or universal quality measure."]),
        Section("Data quality checks", [pd.DataFrame(summaries)]),
    ]
    if rule_rows:
        sections.append(Section("User rules", [pd.DataFrame(rule_rows)]))
    limitations = [
        "A health score is sensitive to the chosen weights and available checks; it should not be compared across datasets without the same policy.",
        "Callable rules are user-defined and their correctness is not independently verified.",
    ]
    return Report(summary=pd.DataFrame(summaries), sections=sections, warnings=warnings, actions=actions, limitations=limitations)
