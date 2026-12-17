"""Base configuration and result objects shared by all reports."""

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


@dataclass
class Warning:
    severity: str = "info"
    message: str = ""

    def __post_init__(self) -> None:
        if self.severity not in {"info", "warn", "critical"}:
            raise ValueError("Warning severity must be info, warn or critical.")


@dataclass
class Action:
    message: str
    reason: str = ""


@dataclass
class Section:
    title: str
    items: list[Any] = field(default_factory=list)


@dataclass
class Report:
    summary: Any
    sections: list[Section] = field(default_factory=list)
    warnings: list[Warning] = field(default_factory=list)
    actions: list[Action] = field(default_factory=list)

    def to_markdown(self) -> str:
        lines = ["# Data Science Report", ""]
        if isinstance(self.summary, pd.DataFrame):
            lines.extend(["## Summary", "", md_table(self.summary, getattr(self, "decimals", 4)), ""])
        elif self.summary is not None:
            lines.extend(["## Summary", "", str(self.summary), ""])
        for section in self.sections:
            lines.extend([f"## {section.title}", ""])
            for item in section.items:
                if isinstance(item, pd.DataFrame):
                    lines.extend([md_table(item, getattr(self, "decimals", 4)), ""])
                else:
                    lines.extend([str(item), ""])
        if self.warnings:
            lines.extend(["## Warnings", ""])
            for item in self.warnings:
                lines.append(f"- **{item.severity}**: {item.message}")
            lines.append("")
        if self.actions:
            lines.extend(["## Suggested next steps", ""])
            for item in self.actions:
                reason = f" ({item.reason})" if item.reason else ""
                lines.append(f"- {item.message}{reason}")
            lines.append("")
        return "\n".join(lines)

    def save(self, path: str | Path) -> Path:
        output = Path(path)
        output.write_text(self.to_markdown(), encoding="utf-8")
        return output
