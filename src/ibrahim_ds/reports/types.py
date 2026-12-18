"""Shared pandas column kind detection."""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
from pandas.api import types as ptypes


def infer_task(series: pd.Series, discrete_max_unique: int = 20) -> str:
    """Infer classification/regression from the observed, non-missing target values."""
    if discrete_max_unique < 1:
        raise ValueError("discrete_max_unique must be at least 1.")

    values = series.dropna()
    if values.empty:
        return "unknown"

    if (
        ptypes.is_object_dtype(series)
        or ptypes.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
        or ptypes.is_bool_dtype(series)
    ):
        return "binary" if values.nunique() == 2 else "multiclass"

    if ptypes.is_numeric_dtype(series) and not ptypes.is_complex_dtype(series):
        unique = values.nunique()
        if unique == 2:
            return "binary"
        numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
        integer_like = bool(np.isfinite(numeric).all() and np.equal(numeric, np.floor(numeric)).all())
        if integer_like and unique <= discrete_max_unique:
            return "multiclass"
        return "regression"

    return "unknown"


def hashable_series(series: pd.Series) -> pd.Series:
    if series.dtype != object:
        return series
    return series.map(lambda value: str(value) if isinstance(value, (list, dict, set)) else value)


def is_text_like(series: pd.Series) -> bool:
    return (
        ptypes.is_object_dtype(series)
        or ptypes.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


def is_numeric(series: pd.Series) -> bool:
    return (
        ptypes.is_numeric_dtype(series)
        and not ptypes.is_bool_dtype(series)
        and not ptypes.is_complex_dtype(series)
    )


def _numeric_parse_ratio(values: pd.Series) -> float:
    converted = pd.to_numeric(values.astype(str).str.strip(), errors="coerce")
    return float(converted.notna().mean()) if len(values) else 0.0


def _date_parse_ratio(values: pd.Series) -> float:
    text = values.astype(str).str.strip()
    looks_like_date = text.str.contains(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}", regex=True)
    if not looks_like_date.mean():
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(text, errors="coerce", format="mixed", utc=True)
    return float(parsed.notna().mean())


def column_kind(
    name: str,
    series: pd.Series,
    *,
    id_name_pattern: str = r"(?i:^id$|_id$|^id_|uuid|guid|_key$)|[a-z]Id$|[a-z]ID$",
    id_unique_ratio: float = 0.99,
    discrete_max_unique: int = 20,
    high_cardinality: int = 50,
    text_min_avg_length: float = 20.0,
    text_min_unique_ratio: float = 0.5,
    parse_success_ratio: float = 0.95,
) -> str:
    values = series.dropna()
    if values.empty:
        return "empty"
    unique = values.nunique()
    if unique == 1:
        return "constant"
    if ptypes.is_datetime64_any_dtype(series):
        return "datetime"
    if ptypes.is_bool_dtype(series) or unique == 2:
        return "binary"

    ratio = unique / len(values)
    name_hint = re.search(id_name_pattern, name) is not None
    if is_numeric(series):
        integer_like = bool(np.isfinite(values).all() and (values % 1 == 0).all())
        if integer_like and ratio >= id_unique_ratio:
            steps = np.diff(np.sort(values.to_numpy(dtype=float)))
            if name_hint or (len(steps) and (steps == 1).all()):
                return "identifier"
        if integer_like and unique <= discrete_max_unique:
            return "numeric_discrete"
        return "numeric_continuous"

    text = values.astype(str)
    if _numeric_parse_ratio(text) >= parse_success_ratio:
        return "number_stored_as_text"
    if _date_parse_ratio(text) >= parse_success_ratio:
        return "date_stored_as_text"
    if ratio >= id_unique_ratio and name_hint:
        return "identifier"
    if ratio >= text_min_unique_ratio and text.str.len().mean() >= text_min_avg_length:
        return "free_text"
    if unique > high_cardinality:
        return "categorical_high_cardinality"
    return "categorical"
