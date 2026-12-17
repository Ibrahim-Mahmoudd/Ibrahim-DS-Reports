import numpy as np
import pandas as pd

from ibrahim_ds.reports.column_report import ColumnReportConfig, column_report
from ibrahim_ds.reports.base import Action, BaseConfig, Section, Warning
from ibrahim_ds.reports.formatting import md_table, metrics_table, percent
from ibrahim_ds.reports.stats import correlation_ratio, cramers_v, psi, safe_numeric
from ibrahim_ds.reports.types import column_kind


def test_base_objects_and_warning_validation() -> None:
    assert BaseConfig().random_state == 42
    assert Warning("critical", "bad").severity == "critical"
    assert Action("review", "evidence").reason == "evidence"
    assert Section("Details").items == []
    try:
        Warning("unexpected", "bad")
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid warning severity was accepted")


def test_formatting_helpers() -> None:
    table = pd.DataFrame({"Metric": ["Rows"], "Value": [3]})
    markdown = md_table(table)
    assert "| Metric | Value |" in markdown
    assert percent(1, 4) == "25.00%"
    assert metrics_table({"Rows": 3}).columns.tolist() == ["Metric", "Value"]


def test_column_kind_and_empty_values() -> None:
    assert column_kind("RecordId", pd.Series([1, 2, 3])) == "identifier"
    assert column_kind("Age", pd.Series([10.0, 20.0, 30.0])) == "numeric_discrete"
    assert column_kind("Sex", pd.Series(["male", "female"])) == "binary"
    assert column_kind("Empty", pd.Series([None, None], dtype="object")) == "empty"


def test_stats_helpers() -> None:
    numeric = pd.Series(["1", "2", None])
    assert safe_numeric(numeric).tolist()[:2] == [1.0, 2.0]
    assert np.isclose(cramers_v(pd.Series(["a", "a", "b"]), pd.Series(["x", "x", "y"])), 1.0)
    assert np.isclose(correlation_ratio(pd.Series(["a", "a", "b", "b"]), pd.Series([1, 1, 2, 2])), 1.0)
    assert psi(pd.Series([1, 1, 2, 2]), pd.Series([2, 2, 3, 3])) >= 0


def test_column_report_empty_and_snapshot_shape() -> None:
    frame = pd.DataFrame({"Age": [10.0, 20.0, None], "Sex": ["m", "f", "m"]})
    report = column_report(frame, config=ColumnReportConfig(), show=False)
    first_markdown = report.to_markdown()
    assert "| Rows | 3 |" in first_markdown
    assert "## Column: `Age`" in first_markdown
    assert column_report(frame, show=False).to_markdown() == first_markdown

    empty_report = column_report(pd.DataFrame({"Empty": pd.Series([], dtype="float64")}), show=False)
    assert "| Rows | 0 |" in empty_report.to_markdown()
