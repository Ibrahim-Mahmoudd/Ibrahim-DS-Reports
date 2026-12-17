"""Formatting helpers for report tables and Markdown."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def format_number(value: Any, decimals: int = 4) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "Yes" if value else "No"
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return "-"
        if value.is_integer() and abs(value) < 1e15:
            return f"{int(value):,}"
        if 0 < abs(value) < 10 ** -decimals:
            return f"{value:.2e}"
        return f"{value:,.{decimals}f}"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    text = str(value)
    return text.replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def md_table(df: pd.DataFrame, decimals: int = 4) -> str:
    header = [format_number(column, decimals) for column in df.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for row in df.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(format_number(value, decimals) for value in row) + " |")
    return "\n".join(lines)


def metrics_table(pairs: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame({
        "Metric": list(pairs),
        "Value": pd.Series(list(pairs.values()), dtype=object),
    })


def percent(part: float, whole: float) -> str:
    return f"{(part / whole if whole else 0):.2%}"
