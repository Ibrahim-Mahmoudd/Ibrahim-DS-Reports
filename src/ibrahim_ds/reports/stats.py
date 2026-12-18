"""Small, explicit statistical helpers used by report modules."""

from __future__ import annotations

import numpy as np
import pandas as pd


def safe_numeric(series: pd.Series) -> pd.Series:
    """Convert to float without changing the caller's data."""
    return pd.to_numeric(series, errors="coerce").astype(float)


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    table = pd.crosstab(a, b)
    if table.size == 0 or table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0
    expected = np.outer(table.sum(axis=1).to_numpy(), table.sum(axis=0).to_numpy()) / table.to_numpy().sum()
    observed = table.to_numpy(dtype=float)
    residual = observed - expected
    chi2 = float((residual ** 2 / expected).sum())
    n = float(observed.sum())
    phi2 = chi2 / n
    r, k = observed.shape
    phi2_corrected = max(0.0, phi2 - ((k - 1) * (r - 1) / (n - 1)))
    r_corrected = r - ((r - 1) ** 2 / (n - 1))
    k_corrected = k - ((k - 1) ** 2 / (n - 1))
    denominator = min(r_corrected - 1, k_corrected - 1)
    return float(np.sqrt(phi2_corrected / denominator)) if denominator > 0 else 0.0


def cramers_v_bias_corrected(a: pd.Series, b: pd.Series) -> float:
    return cramers_v(a, b)


def correlation_ratio(categories: pd.Series, values: pd.Series) -> float:
    numbers = safe_numeric(values)
    valid = numbers.notna() & categories.notna()
    y = numbers[valid]
    groups = categories[valid]
    if y.empty or groups.nunique() < 2:
        return 0.0
    overall = y.mean()
    fractions = []
    for _, group_values in y.groupby(groups):
        fractions.append(len(group_values) * (group_values.mean() - overall) ** 2)
    between = float(sum(fractions))
    total = float(((y - overall) ** 2).sum())
    return float(np.sqrt(between / total)) if total > 0 else 0.0


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population Stability Index with reference-derived bins and a constant-reference fallback."""
    reference = safe_numeric(reference).replace([np.inf, -np.inf], np.nan).dropna()
    current = safe_numeric(current).replace([np.inf, -np.inf], np.nan).dropna()
    if reference.empty or current.empty:
        return float("nan")
    if bins < 1:
        raise ValueError("bins must be >= 1.")
    try:
        if reference.nunique() < 2:
            low = float(min(reference.min(), current.min()))
            high = float(max(reference.max(), current.max()))
            if low == high:
                return 0.0
            edges = np.linspace(low, high, bins + 1)
            edges[0], edges[-1] = -np.inf, np.inf
        else:
            quantile_edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
            edges = np.asarray([-np.inf, *quantile_edges[1:-1], np.inf])
    except (ValueError, TypeError):
        return float("nan")
    ref_counts = np.histogram(reference, bins=edges)[0] + 1e-6
    cur_counts = np.histogram(current, bins=edges)[0] + 1e-6
    ref_share = ref_counts / ref_counts.sum()
    cur_share = cur_counts / cur_counts.sum()
    return float(((cur_share - ref_share) * np.log(cur_share / ref_share)).sum())
