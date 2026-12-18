"""Read-only report primitives shared by every diagnostic report.

Reports describe evidence and possible next steps. They never transform input data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .formatting import md_table


@dataclass(frozen=True)
class BaseConfig:
    random_state: int = 42
    decimals: int = 4


@dataclass(frozen=True)
class Warning:
    severity: str = "info"
    message: str = ""

    def __post_init__(self) -> None:
        if self.severity not in {"info", "warn", "critical"}:
            raise ValueError("Warning severity must be info, warn or critical.")


@dataclass(frozen=True)
class Action:
    """A suggested action for the human reviewer; never an executable command."""

    message: str
    reason: str = ""
    risk: str = ""


@dataclass
class Section:
    title: str
    items: list[Any] = field(default_factory=list)


@dataclass
class Report:
    """A passive, serializable description of diagnostic evidence."""

    summary: Any
    sections: list[Section] = field(default_factory=list)
    warnings: list[Warning] = field(default_factory=list)
    actions: list[Action] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    title: str = "Data Science Diagnostic Report"
    decimals: int = 4

    @property
    def suggested_actions(self) -> list[Action]:
        """Alias that makes the non-executing nature of actions explicit."""
        return self.actions

    def to_markdown(self) -> str:
        lines = [
            f"# {self.title}",
            "",
            "> Read-only diagnostic output. No input data was modified and no suggested action was executed.",
            "",
        ]
        if isinstance(self.summary, pd.DataFrame):
            lines.extend(["## Summary", "", md_table(self.summary, self.decimals), ""])
        elif self.summary is not None:
            lines.extend(["## Summary", "", str(self.summary), ""])

        for section in self.sections:
            lines.extend([f"## {section.title}", ""])
            for item in section.items:
                if isinstance(item, pd.DataFrame):
                    lines.extend([md_table(item, self.decimals), ""])
                else:
                    lines.extend([str(item), ""])

        if self.warnings:
            lines.extend(["## Warnings and severity", ""])
            for item in self.warnings:
                lines.append(f"- **{item.severity.upper()}**: {item.message}")
            lines.append("")

        if self.limitations:
            lines.extend(["## Limitations", ""])
            lines.extend(f"- {item}" for item in self.limitations)
            lines.append("")

        if self.actions:
            lines.extend(["## Suggested actions (human decision required)", ""])
            for item in self.actions:
                reason = f" — Evidence: {item.reason}" if item.reason else ""
                risk = f" — Risk to consider: {item.risk}" if item.risk else ""
                lines.append(f"- {item.message}{reason}{risk}")
            lines.append("")

        return "\n".join(lines)

    def save(self, path: str | Path) -> Path:
        """Save the report artifact; this does not modify any analyzed dataset."""
        output = Path(path)
        output.write_text(self.to_markdown(), encoding="utf-8")
        return output
