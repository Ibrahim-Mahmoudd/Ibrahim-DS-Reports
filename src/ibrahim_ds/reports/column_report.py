"""Full column-by-column dataset report (Ibrahim_DS, profiling stage).

Usage:
    from ibrahim_ds.reports import column_report
    report = column_report(df, target="target_column")  # prints everything
    report.save("report.md")                        # Markdown, works in Notion
    report.summary                                  # one row per column

Every threshold lives in ColumnReportConfig. Nothing is changed in your data.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ibrahim_ds.reports.base import Action, BaseConfig, Report, Section, Warning
from ibrahim_ds.reports.formatting import (
    format_number,
    md_table,
    metrics_table,
    percent,
)
from ibrahim_ds.reports.types import (
    column_kind,
    hashable_series,
    is_numeric,
    is_text_like,
)

try:  # optional: only used for the normality test
    from scipy import stats as scipy_stats
except ImportError:  # pragma: no cover
    scipy_stats = None


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ColumnReportConfig(BaseConfig):
    """All decisions of the report. Override any value to fit your project."""

    # Which parts to build
    include_overview: bool = True
    include_values: bool = True
    include_distribution: bool = True
    include_outliers: bool = True
    include_relationships: bool = True
    include_target: bool = True
    include_glossary: bool = True

    # Type detection
    id_name_pattern: str = r"(?i:^id$|_id$|^id_|uuid|guid|_key$)|[a-z]Id$|[a-z]ID$"
    id_unique_ratio: float = 0.99
    discrete_max_unique: int = 20
    high_cardinality: int = 50
    text_min_avg_length: float = 20.0
    text_min_unique_ratio: float = 0.5
    parse_success_ratio: float = 0.95

    # Missing values
    disguised_missing: tuple[str, ...] = (
        "", "?", "-", "--", "na", "n/a", "nan", "null", "none", "missing", "unknown",
    )
    sentinel_numbers: tuple[float, ...] = (-1, -99, -999, -9999, 999, 9999, 99999)
    missing_warn_ratio: float = 0.05
    missing_high_ratio: float = 0.40

    # Numbers
    quantiles: tuple[float, ...] = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
    iqr_factor: float = 1.5
    z_threshold: float = 3.0
    modified_z_threshold: float = 3.5
    trim_ratio: float = 0.05
    skew_warn: float = 1.0
    alpha: float = 0.05
    histogram_bins: int = 10
    histogram_width: int = 30

    # Categories and samples
    top_values: int = 10
    rare_ratio: float = 0.01
    dominant_ratio: float = 0.95
    sample_size: int = 5
    random_state: int = 42

    # Relationships
    top_relationships: int = 5
    max_categories_for_association: int = 50
    strong_association: float = 0.80
    leakage_association: float = 0.95

    decimals: int = 4


# --------------------------------------------------------------------------- #
# Result containers
# --------------------------------------------------------------------------- #
@dataclass
class ColumnProfile:
    name: str
    kind: str
    sections: dict[str, list[Any]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)

    def add(self, section: str, *items: Any) -> None:
        self.sections.setdefault(section, []).extend(i for i in items if i is not None)


@dataclass
class DatasetReport:
    """Column-profile result with the same passive interface as other reports."""

    overview: pd.DataFrame | None
    summary: pd.DataFrame
    columns: list[ColumnProfile]
    config: ColumnReportConfig

    @property
    def sections(self) -> list[Section]:
        result: list[Section] = []
        if self.overview is not None:
            result.append(Section("Dataset overview", [self.overview]))
        result.append(Section("Column summary", [self.summary]))
        for column in self.columns:
            items: list[Any] = []
            for title, values in column.sections.items():
                items.append(f"### {title}")
                items.extend(values)
            result.append(Section(f"Column: {column.name} ({column.kind})", items))
        return result

    @property
    def warnings(self) -> list[Warning]:
        return [Warning("warn", f"{column.name}: {message}") for column in self.columns for message in column.warnings]

    @property
    def actions(self) -> list[Action]:
        return [Action(f"{column.name}: {message}", "Heuristic suggestion; review in context.") for column in self.columns for message in column.actions]

    @property
    def suggested_actions(self) -> list[Action]:
        return self.actions

    @property
    def limitations(self) -> list[str]:
        return [
            "Column-kind detection and suggested dtypes are heuristics, not domain truth.",
            "Outliers and unusual values are investigation signals, not proof of invalid data.",
            "Target associations are descriptive and do not establish causation or leakage.",
        ]

    @property
    def title(self) -> str:
        return "Column Profiling Diagnostic Report"

    @property
    def decimals(self) -> int:
        return self.config.decimals

    def to_markdown(self) -> str:
        cfg = self.config
        out = ["# Dataset Report", "", "> Read-only diagnostic output. No input data was modified and no suggested action was executed.", ""]
        if self.overview is not None:
            out += ["## Overview", "", _md_table(self.overview, cfg), ""]
        out += ["## Summary (one row per column)", "", _md_table(self.summary, cfg), ""]
        for col in self.columns:
            out += [f"## Column: `{col.name}` ({col.kind})", ""]
            for title, items in col.sections.items():
                out += [f"### {title}", ""]
                for item in items:
                    body = _md_table(item, cfg) if isinstance(item, pd.DataFrame) else str(item)
                    out += [body, ""]
            out += ["### Warnings", ""]
            out += [f"- {w}" for w in col.warnings] or ["- None found by these checks"]
            out += ["", "### Suggested next steps", ""]
            out += [f"- {a}" for a in col.actions] or ["- No special action"]
            out.append("")
        if cfg.include_glossary:
            out += ["## Glossary", "", _GLOSSARY]
        out += ["## Limitations", ""] + [f"- {item}" for item in self.limitations]
        return "\n".join(out)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(self.to_markdown(), encoding="utf-8")
        return path


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def _fmt(value: Any, cfg: ColumnReportConfig) -> str:
    return format_number(value, cfg.decimals)


def _md_table(df: pd.DataFrame, cfg: ColumnReportConfig) -> str:
    return md_table(df, cfg.decimals)


def _metrics(pairs: dict[str, Any]) -> pd.DataFrame:
    return metrics_table(pairs)


def _pct(part: float, whole: float) -> str:
    return percent(part, whole)


# --------------------------------------------------------------------------- #
# Type detection
# --------------------------------------------------------------------------- #
def _hashable(series: pd.Series) -> pd.Series:
    return hashable_series(series)


def _is_text_like(series: pd.Series) -> bool:
    return is_text_like(series)


def _is_number(series: pd.Series) -> bool:
    return is_numeric(series)


def _detect_kind(name: str, series: pd.Series, cfg: ColumnReportConfig) -> str:
    return column_kind(
        name,
        series,
        id_name_pattern=cfg.id_name_pattern,
        id_unique_ratio=cfg.id_unique_ratio,
        discrete_max_unique=cfg.discrete_max_unique,
        high_cardinality=cfg.high_cardinality,
        text_min_avg_length=cfg.text_min_avg_length,
        text_min_unique_ratio=cfg.text_min_unique_ratio,
        parse_success_ratio=cfg.parse_success_ratio,
    )


# --------------------------------------------------------------------------- #
# Sections shared by all columns
# --------------------------------------------------------------------------- #
def _suggest_dtype(series: pd.Series, kind: str) -> str:
    values = series.dropna()
    if values.empty:
        return "drop the column"
    if _is_number(series):
        if np.isfinite(values).all() and (values % 1 == 0).all():
            low, high = values.min(), values.max()
            for dtype in ("int8", "int16", "int32", "int64"):
                info = np.iinfo(dtype)
                if info.min <= low and high <= info.max:
                    return dtype.capitalize() if series.isna().any() else dtype
        return "float32 (only if the lost precision is OK) / float64"
    if kind in {"categorical", "binary", "constant"} and _is_text_like(series):
        return "category"
    if kind == "number_stored_as_text":
        return "numeric (pd.to_numeric)"
    if kind == "date_stored_as_text":
        return "datetime (pd.to_datetime)"
    return str(series.dtype)


def _overview_section(profile: ColumnProfile, series: pd.Series, cfg: ColumnReportConfig) -> None:
    total, values = len(series), series.dropna()
    missing = total - len(values)
    unique = values.nunique()
    is_na = series.isna()
    longest_gap = int(is_na.groupby((~is_na).cumsum()).sum().max()) if total else 0
    profile.add("Identity and quality", _metrics({
        "Stored dtype": str(series.dtype),
        "Detected kind": profile.kind,
        "Suggested dtype": _suggest_dtype(series, profile.kind),
        "Memory (KB)": series.memory_usage(index=False, deep=True) / 1024,
        "Rows": total,
        "Non-missing": len(values),
        "Missing": missing,
        "Missing %": _pct(missing, total),
        "Longest run of missing rows": longest_gap,
        "Distinct values": unique,
        "Distinct %": _pct(unique, len(values)),
        "Values that appear once": int((values.value_counts() == 1).sum()),
        "Repeated entries": len(values) - unique,
        "Sorted ascending": _monotonic(values, "is_monotonic_increasing"),
        "Sorted descending": _monotonic(values, "is_monotonic_decreasing"),
    }))

    ratio = missing / total if total else 0
    if ratio >= cfg.missing_high_ratio:
        profile.warnings.append(f"Very high missing ratio ({ratio:.1%}).")
        profile.actions.append("Test a missing-flag feature. Drop only if it gives no signal.")
    elif ratio > 0:
        level = "Important" if ratio >= cfg.missing_warn_ratio else "Small"
        profile.warnings.append(f"{level} amount of missing values ({ratio:.1%}).")
        profile.actions.append("Find why values are missing, then impute using train data only.")

    if _is_text_like(series) and len(values):
        cleaned = values.astype(str).str.strip().str.lower()
        hidden = cleaned[cleaned.isin(cfg.disguised_missing)]
        if len(hidden):
            profile.warnings.append(
                f"{len(hidden)} hidden missing values: {sorted(set(hidden))}."
            )
            profile.actions.append("Replace these tokens with NaN before imputing.")


def _monotonic(values: pd.Series, attribute: str) -> Any:
    try:
        return bool(getattr(pd.Index(values), attribute))
    except TypeError:
        return "Cannot compare"


def _values_section(profile: ColumnProfile, series: pd.Series, cfg: ColumnReportConfig) -> None:
    values = series.dropna()
    if values.empty:
        return
    counts = series.value_counts(dropna=False)
    top = counts.head(cfg.top_values)
    profile.add("Values", f"**Top {len(top)} values**", pd.DataFrame({
        "Value": ["(missing)" if pd.isna(v) else str(v) for v in top.index],
        "Count": top.to_numpy(),
        "Percent": [_pct(c, len(series)) for c in top],
    }))
    sample = values.sample(min(cfg.sample_size, len(values)), random_state=cfg.random_state)
    profile.add(
        "Values",
        f"**First values:** {', '.join(_fmt(v, cfg) for v in values.head(cfg.sample_size))}",
        f"**Random values:** {', '.join(_fmt(v, cfg) for v in sample)}",
    )
    share = values.value_counts(normalize=True).iloc[0]
    if share >= cfg.dominant_ratio and profile.kind != "constant":
        profile.warnings.append(f"One value covers {share:.1%} of the column (near constant).")


# --------------------------------------------------------------------------- #
# Kind-specific sections
# --------------------------------------------------------------------------- #
def _histogram(values: pd.Series, cfg: ColumnReportConfig) -> str:
    counts, edges = np.histogram(values, bins=cfg.histogram_bins)
    peak = max(counts.max(), 1)
    lines = [
        f"{left:>14,.2f} to {right:>14,.2f} | "
        f"{'#' * int(round(cfg.histogram_width * c / peak))} {c}"
        for left, right, c in zip(edges[:-1], edges[1:], counts)
    ]
    return "```\n" + "\n".join(lines) + "\n```"


def _numeric_section(profile: ColumnProfile, series: pd.Series, cfg: ColumnReportConfig) -> None:
    raw = pd.to_numeric(series.dropna()).astype(float)
    infinite = int(np.isinf(raw).sum())
    values = raw[np.isfinite(raw)]
    if infinite:
        profile.warnings.append(f"{infinite} infinite values.")
        profile.actions.append("Replace inf with NaN or a valid limit.")
    if values.empty:
        return

    n, mean, median, std = len(values), values.mean(), values.median(), values.std()
    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    mad = (values - median).abs().median()
    cut = int(n * cfg.trim_ratio)
    trimmed = values.sort_values().iloc[cut:n - cut].mean()
    skew, kurt = values.skew(), values.kurt()
    sem = std / np.sqrt(n)

    profile.add("Numeric statistics", _metrics({
        "Sum": values.sum(),
        "Mean": mean,
        f"Trimmed mean ({cfg.trim_ratio:.0%} each side)": trimmed,
        "Median": median,
        "Mode": values.mode().iloc[0],
        "Standard deviation": std,
        "Variance": values.var(),
        "Standard error of the mean": sem,
        "95% CI of the mean (approx.)": f"{_fmt(mean - 1.96 * sem, cfg)} to {_fmt(mean + 1.96 * sem, cfg)}",
        "Coefficient of variation": std / mean if mean else np.nan,
        "Minimum": values.min(),
        "Maximum": values.max(),
        "Range": values.max() - values.min(),
        "IQR": iqr,
        "MAD (median absolute deviation)": mad,
        "Skew": skew,
        "Excess kurtosis": kurt,
        "Zeros": int((values == 0).sum()),
        "Negative values": int((values < 0).sum()),
        "All whole numbers": bool((values % 1 == 0).all()),
    }))
    profile.add("Numeric statistics", "**Percentiles**", _metrics(
        {f"P{q * 100:g}": values.quantile(q) for q in cfg.quantiles}
    ))

    sentinels = {s: int((values == s).sum()) for s in cfg.sentinel_numbers}
    sentinels = {k: v for k, v in sentinels.items() if v}
    if sentinels:
        profile.warnings.append(f"Possible fake missing codes (value: count): {sentinels}.")

    if cfg.include_distribution:
        profile.add("Distribution", _histogram(values, cfg))
        if scipy_stats is not None and n >= 20 and std > 0:
            p_value = float(scipy_stats.normaltest(values).pvalue)
            verdict = "rejected" if p_value < cfg.alpha else "not rejected"
            profile.add("Distribution", (
                f"**Normality test (D'Agostino):** p = {_fmt(p_value, cfg)}, "
                f"normal shape {verdict} at alpha = {cfg.alpha}."
            ))
    if abs(skew) >= cfg.skew_warn:
        side = "right" if skew > 0 else "left"
        profile.warnings.append(f"Strong {side} skew ({skew:.2f}).")
        option = "log1p" if values.min() >= 0 and skew > 0 else "Yeo-Johnson"
        profile.actions.append(f"For linear or distance models, test {option}. Trees do not need it.")

    if cfg.include_outliers:
        low, high = q1 - cfg.iqr_factor * iqr, q3 + cfg.iqr_factor * iqr
        by_iqr = int(((values < low) | (values > high)).sum())
        by_z = int((((values - mean) / std).abs() > cfg.z_threshold).sum()) if std > 0 else 0
        by_mz = (
            int(((0.6745 * (values - median) / mad).abs() > cfg.modified_z_threshold).sum())
            if mad > 0 else "Not defined (MAD = 0)"
        )
        profile.add("Outliers", _metrics({
            "IQR lower limit": low,
            "IQR upper limit": high,
            "Outliers by IQR": by_iqr,
            "Outliers by IQR %": _pct(by_iqr, n),
            f"Outliers by z-score (> {cfg.z_threshold})": by_z,
            f"Outliers by modified z-score (> {cfg.modified_z_threshold})": by_mz,
        }))
        if by_iqr:
            profile.warnings.append(f"{by_iqr} values are outside the IQR limits.")
            profile.actions.append("Check if outliers are errors or real rare cases before changing them.")
        if iqr == 0:
            profile.warnings.append("IQR is 0, so the IQR outlier rule is not reliable here.")


def _category_section(profile: ColumnProfile, series: pd.Series, cfg: ColumnReportConfig) -> None:
    values = series.dropna().astype(str)
    if values.empty:
        return
    share = values.value_counts(normalize=True)
    entropy = float(-(share * np.log2(share)).sum())
    rare = share[share < cfg.rare_ratio]
    normal = values.str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    variants = values.groupby(normal).unique()
    variants = variants[variants.map(len) > 1]
    lengths = values.str.len()

    profile.add("Categories and text", _metrics({
        "Entropy (bits)": entropy,
        "Normalized entropy (0 to 1)": entropy / np.log2(len(share)) if len(share) > 1 else 0.0,
        "Most / least frequent ratio": share.iloc[0] / share.iloc[-1],
        f"Rare values (< {cfg.rare_ratio:.0%})": len(rare),
        "Rows covered by rare values": _pct(rare.sum(), 1),
        "Shortest length": int(lengths.min()),
        "Average length": lengths.mean(),
        "Longest length": int(lengths.max()),
        "Average word count": values.str.split().str.len().mean(),
        "With leading or trailing spaces": int((values != values.str.strip()).sum()),
        "Containing digits": int(values.str.contains(r"\d").sum()),
        "Spelling groups (case or spaces)": len(variants),
    }))

    shapes = (values.str.replace(r"[^\W\d_]", "A", regex=True)
              .str.replace(r"\d", "9", regex=True)
              .value_counts().head(cfg.sample_size))
    profile.add("Categories and text", "**Common patterns** (A = letter, 9 = digit)",
                pd.DataFrame({"Pattern": shapes.index, "Count": shapes.to_numpy()}))

    if len(variants):
        examples = [list(map(repr, v)) for v in variants.head(cfg.sample_size)]
        profile.warnings.append(f"Same category written in different ways: {examples}.")
        profile.actions.append("Normalize case and spaces.")
    if profile.kind == "categorical" and len(rare):
        profile.actions.append("Group rare categories into 'Other' (learn the list from train only).")
    if profile.kind == "categorical_high_cardinality":
        profile.actions.append("Avoid plain one-hot. Test frequency or out-of-fold target encoding.")
    elif profile.kind == "categorical":
        profile.actions.append("One-hot for nominal values, ordinal encoding only if there is a real order.")
    elif profile.kind == "free_text":
        profile.actions.append("Extract features (titles, keywords, length) or use TF-IDF / embeddings.")


def _datetime_section(profile: ColumnProfile, series: pd.Series, cfg: ColumnReportConfig) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dates = pd.to_datetime(series.dropna(), errors="coerce", format="mixed", utc=True).dropna()
    if dates.empty:
        return
    ordered = dates.sort_values()
    gaps = ordered.drop_duplicates().diff().dropna()
    future = int((dates > pd.Timestamp.now(tz="UTC")).sum())
    profile.add("Dates", _metrics({
        "Earliest": ordered.iloc[0],
        "Latest": ordered.iloc[-1],
        "Span": ordered.iloc[-1] - ordered.iloc[0],
        "Median gap between distinct dates": gaps.median() if len(gaps) else "-",
        "Largest gap": gaps.max() if len(gaps) else "-",
        "Future dates": future,
        "Has time of day": bool((dates.dt.normalize() != dates).any()),
    }))
    for label, part in (("Year", dates.dt.year), ("Month", dates.dt.month),
                        ("Weekday (0 = Monday)", dates.dt.weekday)):
        counts = part.value_counts().sort_index()
        profile.add("Dates", f"**By {label}**",
                    pd.DataFrame({label: counts.index, "Count": counts.to_numpy()}))
    if future:
        profile.warnings.append(f"{future} dates are in the future.")
    profile.actions.append("Create year, month, weekday and elapsed-time features. Consider a time-based split.")


_KIND_ACTIONS = {
    "empty": "Drop: it has no information.",
    "constant": "Drop from features: it has no variation.",
    "identifier": "Do not use as a feature. Keep it for joins, tracking or submission.",
    "number_stored_as_text": "Convert with pd.to_numeric and inspect the values that fail.",
    "date_stored_as_text": "Convert with pd.to_datetime and set the format explicitly.",
    "binary": "Map to 0 / 1 and check the class balance.",
}


# --------------------------------------------------------------------------- #
# Relationships
# --------------------------------------------------------------------------- #
def _cramers_v(a: pd.Series, b: pd.Series) -> float:
    """Bias-corrected Cramér's V between two categorical columns."""
    table = pd.crosstab(a, b).to_numpy(dtype=float)
    n = table.sum()
    if n < 2 or min(table.shape) < 2:
        return np.nan
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / n
    phi2 = ((table - expected) ** 2 / expected).sum() / n
    r, k = table.shape
    phi2 = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    r_adj = r - (r - 1) ** 2 / (n - 1)
    k_adj = k - (k - 1) ** 2 / (n - 1)
    denom = min(r_adj - 1, k_adj - 1)
    return float(np.sqrt(phi2 / denom)) if denom > 0 else np.nan


def _eta_squared(groups: pd.Series, numbers: pd.Series) -> float:
    """Share of the numeric variance that is explained by the groups."""
    data = pd.DataFrame({"g": groups, "x": numbers}).dropna()
    total = ((data.x - data.x.mean()) ** 2).sum()
    if not total:
        return np.nan
    stats = data.groupby("g", observed=True).x.agg(["mean", "size"])
    return float((stats["size"] * (stats["mean"] - data.x.mean()) ** 2).sum() / total)


def _can_associate(series: pd.Series, cfg: ColumnReportConfig) -> bool:
    return 1 < series.nunique() <= cfg.max_categories_for_association


def _relationship_section(
    profile: ColumnProfile, name: str, data: pd.DataFrame, cfg: ColumnReportConfig
) -> None:
    series = data[name]
    rows: list[dict[str, Any]] = []
    for other in data.columns:
        if other == name:
            continue
        candidate = data[other]
        if _is_number(series) and _is_number(candidate):
            pair = pd.DataFrame({"a": series, "b": candidate}).replace([np.inf, -np.inf], np.nan).dropna()
            if len(pair) < 3 or pair.a.nunique() < 2 or pair.b.nunique() < 2:
                continue
            pearson = pair.a.corr(pair.b)
            spearman = pair.a.rank().corr(pair.b.rank())
            rows.append({"Other column": other, "Measure": "Pearson / Spearman",
                         "Value": f"{pearson:.3f} / {spearman:.3f}",
                         "Strength": max(abs(pearson), abs(spearman))})
        elif _can_associate(series, cfg) and _can_associate(candidate, cfg):
            value = _cramers_v(series, candidate)
            if not np.isnan(value):
                rows.append({"Other column": other, "Measure": "Cramér's V",
                             "Value": f"{value:.3f}", "Strength": value})
    if rows:
        table = pd.DataFrame(rows).sort_values("Strength", ascending=False)
        profile.add("Relationships with other columns", table.head(cfg.top_relationships))
        strong = table[table.Strength >= cfg.strong_association]["Other column"].tolist()
        if strong:
            profile.warnings.append(f"Very strong relation with {strong} (possible redundancy).")

    missing = series.isna()
    if missing.any() and not missing.all():
        others = data.drop(columns=name).isna()
        others = others.loc[:, (others.nunique() > 1)]
        if not others.empty:
            linked = others.astype(float).corrwith(missing.astype(float))
            linked = linked.sort_values(key=np.abs, ascending=False).head(cfg.top_relationships)
            profile.add("Relationships with other columns", "**Missing together with** (-1 to 1)",
                        pd.DataFrame({"Column": linked.index, "Correlation": linked.to_numpy()}))


def _target_section(
    profile: ColumnProfile, name: str, data: pd.DataFrame, target: str, cfg: ColumnReportConfig
) -> None:
    pair = data[[name, target]].dropna(subset=[target])
    x, y = pair[name], pair[target]
    if _is_number(x):
        x = x.replace([np.inf, -np.inf], np.nan)
    if _is_number(y):
        y = y.replace([np.inf, -np.inf], np.nan)
    if y.nunique() < 2:
        return
    y_is_class = not _is_number(y) or y.nunique() <= cfg.discrete_max_unique
    x_is_number = _is_number(x) and x.nunique() > cfg.discrete_max_unique
    title = f"Relation with target `{target}`"
    strength = np.nan
    skip = profile.kind in {"identifier", "free_text", "empty", "constant"}

    if not skip and x_is_number and y_is_class:
        stats = x.groupby(y, observed=True).agg(["count", "mean", "median", "std"])
        strength = np.sqrt(_eta_squared(y, x))
        profile.add(title, stats.reset_index(), f"**Correlation ratio (eta):** {_fmt(strength, cfg)}")
        if y.nunique() == 2:
            valid = x.notna()
            positive = sorted(y.unique(), key=str)[-1]
            is_pos = (y[valid] == positive)
            n_pos, n_neg = int(is_pos.sum()), int((~is_pos).sum())
            if n_pos and n_neg:
                auc = (x[valid].rank()[is_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
                profile.add(title, f"**Single-column ROC AUC** (positive = {positive}): {_fmt(float(auc), cfg)}")
                strength = max(strength, abs(2 * auc - 1))
    elif not skip and x_is_number:
        pearson, spearman = x.corr(y), x.rank().corr(y.rank())
        strength = max(abs(pearson), abs(spearman))
        profile.add(title, f"**Pearson:** {_fmt(float(pearson), cfg)}, **Spearman:** {_fmt(float(spearman), cfg)}")
    elif not skip and _can_associate(x, cfg):
        if y_is_class:
            counts = pd.crosstab(x, y)
            rates = counts.div(counts.sum(axis=1), axis=0).map(lambda v: f"{v:.1%}")
            rates.columns = [f"{target}={c}" for c in rates.columns]
            rates.insert(0, "rows", counts.sum(axis=1))
            profile.add(title, rates.reset_index())
            strength = _cramers_v(x, y)
            profile.add(title, f"**Cramér's V:** {_fmt(strength, cfg)}")
        else:
            stats = y.groupby(x, observed=True).agg(["count", "mean", "median", "std"])
            profile.add(title, stats.reset_index())
            strength = np.sqrt(_eta_squared(x, y))
            profile.add(title, f"**Correlation ratio (eta):** {_fmt(strength, cfg)}")

    missing = x.isna()
    if missing.any() and not missing.all():
        group = np.where(missing, "missing", "present")
        if _is_number(y):
            table = y.groupby(group).agg(["count", "mean"]).rename_axis("Value is").reset_index()
        else:
            table = pd.crosstab(group, y, normalize="index").rename_axis("Value is").reset_index()
        profile.add(title, "**Target when this column is missing vs present**", table)

    if strength >= cfg.leakage_association:
        profile.warnings.append(f"Almost perfect relation with the target ({strength:.3f}).")
        profile.actions.append("Check for data leakage: is this value known at prediction time?")


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def _dataset_overview(df: pd.DataFrame, data: pd.DataFrame) -> pd.DataFrame:
    cells = df.size
    missing = int(df.isna().sum().sum())
    duplicated_rows = int(data.duplicated().sum())
    signatures = [tuple(data[c].astype(str)) for c in data.columns]
    return _metrics({
        "Rows": len(df),
        "Columns": df.shape[1],
        "Cells": cells,
        "Missing cells": missing,
        "Missing %": _pct(missing, cells),
        "Rows with any missing value": int(df.isna().any(axis=1).sum()),
        "Duplicated rows": duplicated_rows,
        "Columns with identical content": len(signatures) - len(set(signatures)),
        "Memory (MB)": df.memory_usage(deep=True).sum() / 1024 ** 2,
        "Dtypes": ", ".join(f"{k}: {v}" for k, v in df.dtypes.astype(str).value_counts().items()),
    })


def profile_dataset(
    df: pd.DataFrame,
    target: str | None = None,
    columns: list[str] | None = None,
    config: ColumnReportConfig | None = None,
) -> DatasetReport:
    """Build the report without printing. The input DataFrame is not modified."""
    cfg = config or ColumnReportConfig()
    if df.columns.duplicated().any():
        raise ValueError("Column names must be unique.")
    df = df.rename(columns=str)
    if df.columns.duplicated().any():
        raise ValueError("Column names must be unique after converting them to text.")
    if target is not None and target not in df.columns:
        raise KeyError(f"Target column not found: {target!r}")
    selected = list(df.columns) if columns is None else [str(c) for c in columns]
    unknown = [c for c in selected if c not in df.columns]
    if unknown:
        raise KeyError(f"Columns not found: {unknown}")

    data = pd.DataFrame({c: _hashable(df[c]) for c in df.columns}, index=df.index)
    profiles: list[ColumnProfile] = []
    summary: list[dict[str, Any]] = []

    for name in selected:
        series = data[name]
        profile = ColumnProfile(name=name, kind=_detect_kind(name, series, cfg))
        if cfg.include_overview:
            _overview_section(profile, series, cfg)
        if cfg.include_values:
            _values_section(profile, series, cfg)

        if profile.kind.startswith("numeric") or (profile.kind in {"identifier", "binary"} and _is_number(series)):
            _numeric_section(profile, series, cfg)
        elif profile.kind == "number_stored_as_text":
            _numeric_section(profile, pd.to_numeric(series.astype(str).str.strip(), errors="coerce"), cfg)
        elif profile.kind in {"datetime", "date_stored_as_text"}:
            _datetime_section(profile, series, cfg)
        elif _is_text_like(series):
            _category_section(profile, series, cfg)

        if profile.kind in _KIND_ACTIONS:
            profile.actions.insert(0, _KIND_ACTIONS[profile.kind])
        if profile.kind == "identifier":  # statistics of an ID have no meaning
            profile.actions = profile.actions[:1]
            profile.warnings = [w for w in profile.warnings if "missing" in w.lower() and "codes" not in w]
            profile.warnings.append("This is an ID: its mean, sum and skew have no business meaning.")

        if cfg.include_relationships and profile.kind not in {"identifier", "empty", "constant"}:
            _relationship_section(profile, name, data, cfg)
        if cfg.include_target and target is not None and name != target:
            _target_section(profile, name, data, target, cfg)

        profiles.append(profile)
        summary.append({
            "Column": name,
            "Dtype": str(series.dtype),
            "Kind": profile.kind,
            "Missing %": _pct(series.isna().sum(), len(series)),
            "Distinct": int(series.nunique()),
            "Warnings": len(profile.warnings),
        })

    return DatasetReport(
        overview=_dataset_overview(df, data) if cfg.include_overview else None,
        summary=pd.DataFrame(summary, columns=["Column", "Dtype", "Kind", "Missing %", "Distinct", "Warnings"]),
        columns=profiles,
        config=cfg,
    )


def column_report(
    df: pd.DataFrame,
    target: str | None = None,
    columns: list[str] | None = None,
    config: ColumnReportConfig | None = None,
    save_to: str | Path | None = None,
    show: bool = True,
) -> DatasetReport:
    """Build the report, show it (rendered in Jupyter) and optionally save it."""
    report = profile_dataset(df, target=target, columns=columns, config=config)
    if show:
        _show(report.to_markdown())
    if save_to is not None:
        report.save(save_to)
    return report


def _show(markdown: str) -> None:
    try:
        from IPython import get_ipython
        from IPython.display import Markdown, display

        if get_ipython() is not None and "IPKernelApp" in get_ipython().config:
            display(Markdown(markdown))
            return
    except ImportError:
        pass
    print(markdown)


_GLOSSARY = """- **Mean**: sum / n. Moves a lot with outliers. **Median**: the middle value. Much more stable.
- **Standard deviation**: sqrt( sum((x - mean)^2) / (n - 1) ). Typical distance from the mean.
- **Coefficient of variation**: std / mean. Only meaningful for positive ratio data.
- **IQR**: P75 - P25. IQR limits: P25 - 1.5*IQR and P75 + 1.5*IQR.
- **MAD**: median( |x - median| ). Modified z = 0.6745 * (x - median) / MAD.
- **Skew**: 0 is symmetric, positive has a long right tail, negative a long left tail.
- **Excess kurtosis**: 0 is like a normal curve, positive has heavier tails, -1.2 is like a uniform shape.
- **Entropy**: -sum(p * log2(p)). Higher means the values are more spread.
- **Pearson**: linear relation. **Spearman**: relation of the ranks (monotonic). Both from -1 to 1.
- **Cramér's V**: relation between two categorical columns, 0 to 1.
- **Eta**: how much group membership explains a numeric value, 0 to 1.
- **ROC AUC**: 0.5 is no separation. Near 0 or 1 is strong separation.
"""