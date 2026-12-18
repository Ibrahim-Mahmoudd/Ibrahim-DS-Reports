"""Read-only before-versus-after preprocessing audit report."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import Action, BaseConfig, Report, Section, Warning


@dataclass(frozen=True)
class PreprocessingConfig(BaseConfig):
    histogram_bins: int = 10


def preprocessing_report(
    before: pd.DataFrame,
    after: pd.DataFrame,
    target: str | None = None,
    mapping: dict[str, str] | None = None,
    config: PreprocessingConfig | None = None,
) -> Report:
    cfg = config or PreprocessingConfig()
    mapping = dict(mapping or {})
    if cfg.histogram_bins < 1:
        raise ValueError("histogram_bins must be >= 1.")
    if len(set(mapping.values())) != len(mapping.values()):
        raise ValueError("Rename mapping must not map multiple source columns to the same destination.")
    invalid_mapping = {old: new for old, new in mapping.items() if old not in before.columns or new not in after.columns}
    if invalid_mapping:
        raise KeyError(f"Rename mapping references missing source/destination columns: {invalid_mapping}")

    renamed_pairs = [(old, new) for old, new in mapping.items() if old != new]
    mapped_old = {old for old, _ in renamed_pairs}
    mapped_new = {new for _, new in renamed_pairs}
    removed = [column for column in before.columns if column not in after.columns and column not in mapped_old]
    added = [column for column in after.columns if column not in before.columns and column not in mapped_new]

    compare_pairs: list[tuple[str, str]] = []
    for column in before.columns:
        destination = mapping.get(column, column)
        if destination in after.columns:
            compare_pairs.append((column, destination))

    changes: list[dict] = []
    warnings: list[Warning] = []
    for old_name, new_name in compare_pairs:
        old, new = before[old_name], after[new_name]
        old_numeric = pd.to_numeric(old, errors="coerce").replace([np.inf, -np.inf], np.nan)
        new_numeric = pd.to_numeric(new, errors="coerce").replace([np.inf, -np.inf], np.nan)
        changes.append({
            "Column before": old_name,
            "Column after": new_name,
            "Renamed": old_name != new_name,
            "Rows before": len(old),
            "Rows after": len(new),
            "Dtype before": str(old.dtype),
            "Dtype after": str(new.dtype),
            "Missing before": int(old.isna().sum()),
            "Missing after": int(new.isna().sum()),
            "Distinct before": int(old.nunique(dropna=True)),
            "Distinct after": int(new.nunique(dropna=True)),
            "Infinite before": int(np.isinf(old_numeric.to_numpy(dtype=float)).sum()),
            "Infinite after": int(np.isinf(new_numeric.to_numpy(dtype=float)).sum()),
        })
        if new.isna().sum() > old.isna().sum():
            warnings.append(Warning("warn", f"{old_name} -> {new_name}: missing values increased."))
        if old.nunique(dropna=True) > 1 and new.nunique(dropna=True) == 1:
            warnings.append(Warning("critical", f"{old_name} -> {new_name}: became constant."))

    if target is not None and target not in before.columns and target not in after.columns:
        raise KeyError(f"Target column {target!r} is absent from both datasets.")
    target_before = mapping.get(target, target) if target else None
    target_after = target_before if target_before in after.columns else target
    sections = [
        Section("Shape changes", [pd.DataFrame({"Metric": ["Rows", "Columns"], "Before": [len(before), before.shape[1]], "After": [len(after), after.shape[1]]})]),
        Section("Added, removed and renamed", [
            pd.DataFrame({"Added columns": added or ["None"]}),
            pd.DataFrame({"Removed columns": removed or ["None"]}),
            pd.DataFrame([{"Old": old, "New": new} for old, new in renamed_pairs] or [{"Old": "None", "New": "None"}]),
        ]),
        Section("Per-column changes", [pd.DataFrame(changes)]),
    ]
    if target and target in before.columns and target_after in after.columns:
        sections.append(Section("Target distribution", [
            pd.DataFrame({
                "Stage": ["Before", "After"],
                "Rows": [len(before), len(after)],
                "Missing": [int(before[target].isna().sum()), int(after[target_after].isna().sum())],
                "Distinct": [int(before[target].nunique(dropna=True)), int(after[target_after].nunique(dropna=True))],
            }),
            before[target].value_counts(dropna=False, normalize=True).rename("Before %").to_frame().join(
                after[target_after].value_counts(dropna=False, normalize=True).rename("After %"), how="outer"
            ).fillna(0),
        ]))
    actions = []
    if len(before) != len(after):
        actions.append(Action("Investigate row additions/removals and verify that the same population is being compared.", f"Rows changed from {len(before)} to {len(after)}.", "A row-count change may be intentional, but can also introduce selection bias."))
    return Report(
        summary=pd.DataFrame(changes),
        sections=sections,
        warnings=warnings,
        actions=actions,
        limitations=[
            "This report compares aggregate column properties; it does not prove row-level correspondence unless stable row keys are supplied and checked separately.",
            "The report never applies the supplied rename mapping; it uses it only to align before/after columns for comparison.",
        ],
    )
