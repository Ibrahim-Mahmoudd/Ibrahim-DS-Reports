import numpy as np
import pandas as pd

from ibrahim_ds.reports.types import infer_task


def test_string_binary_target_is_binary() -> None:
    assert infer_task(pd.Series(["yes", "no", "yes", "no"])) == "binary"


def test_numeric_two_class_target_is_binary() -> None:
    assert infer_task(pd.Series([1, 2, 1, 2])) == "binary"


def test_numeric_discrete_target_is_multiclass() -> None:
    assert infer_task(pd.Series([1, 2, 3, 4, 5])) == "multiclass"


def test_continuous_numeric_target_is_regression() -> None:
    assert infer_task(pd.Series([1.1, 2.2, 3.3, 4.4, 5.5])) == "regression"


def test_all_missing_target_is_unknown() -> None:
    assert infer_task(pd.Series([np.nan, np.nan])) == "unknown"


def test_boolean_target_is_binary() -> None:
    assert infer_task(pd.Series([True, False, True, False])) == "binary"


def test_discrete_max_unique_is_configurable() -> None:
    target = pd.Series([1, 2, 3, 4, 5])
    assert infer_task(target, discrete_max_unique=4) == "regression"
    assert infer_task(target, discrete_max_unique=5) == "multiclass"
