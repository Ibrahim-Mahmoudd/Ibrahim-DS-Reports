"""Before-versus-after preprocessing report."""

from __future__ import annotations

from dataclasses import dataclass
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
    mapping = mapping or {}
    removed = [column for column in before.columns if column not in after.columns and column not in mapping]
    added = [column for column in after.columns if column not in before.columns]
    renamed = [{"Old": old, "New": new} for old, new in mapping.items() if old != new]

    common = [column for column in before.columns if column in after.columns]
    changes: list[dict] = []
    warnings: list[Warning] = []
    actions: list[Action] = []
    for column in common:
        old = before[column]
        new = after[column]
        change = {
            "Column": column,
            "Rows before": len(old),
            "Rows after": len(new),
            "Dtype before": str(old.dtype),
            "Dtype after": str(new.dtype),
            "Missing before": int(old.isna().sum()),
            "Missing after": int(new.isna().sum()),
            "Distinct before": int(old.nunique()),
            "Distinct after": int(new.nunique()),
        }
        changes.append(change)
        if change["Missing after"] > change["Missing before"]:
            warnings.append(Warning("warn", f"{column}: missing values increased from {change['Missing before']} to {change['Missing after']}."))
        if change["Distinct after"] == 1 and change["Distinct before"] > 1:
            warnings.append(Warning("critical", f"{column}: became constant ({change['Distinct after']} distinct value)."))

    removed_rows = pd.DataFrame({"Removed columns": removed}) if removed else pd.DataFrame({"Removed columns": ["None"]})
    added_rows = pd.DataFrame({"Added columns": added}) if added else pd.DataFrame({"Added columns": ["None"]})
    renamed_rows = pd.DataFrame(renamed) if renamed else pd.DataFrame({"Old": ["None"], "New": ["None"]})
    sections = [
        Section("Shape changes", [pd.DataFrame({"Metric": ["Rows", "Columns"], "Before": [len(before), before.shape[1]], "After": [len(after), after.shape[1]]})]),
        Section("Added, removed and renamed", [added_rows, removed_rows, renamed_rows]),
        Section("Per-column changes", [pd.DataFrame(changes)]),
    ]
    if target and target in before and target in after:
        balance = pd.DataFrame({
            "Stage": ["Before", "After"],
            "Rows": [len(before), len(after)],
            "Target rate": [pd.to_numeric(before[target], errors="coerce").mean(), pd.to_numeric(after[target], errors="coerce").mean()],
        })
        sections.append(Section("Class or target balance", [balance]))
    if len(before) != len(after):
        actions.append(Action("Compare removed rows against retained rows on keys and target.", f"Rows changed from {len(before)} to {len(after)}"))
    return Report(summary=pd.DataFrame(changes), sections=sections, warnings=warnings, actions=actions)
