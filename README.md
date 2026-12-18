# Ibrahim-DS-Reports

A comprehensive, read-only data science diagnostic and reporting toolkit. It
helps data scientists understand datasets, discover potential issues,
investigate evidence, and make informed decisions without automatically
modifying data.

## Installation

```bash
python -m pip install -e .
```

## Quick start

```python
import pandas as pd

from ibrahim_ds.reports import (
    column_report,
    dataset_health_report,
    target_report,
)

df = pd.read_csv("your_data.csv")

column_report(df).save("reports/column_report.md")
dataset_health_report(df).save("reports/data_health.md")
target_report(df, target="target_column").save("reports/target.md")
```

The package includes:

- `column_report`
- `dataset_health_report`
- `target_report`
- `missing_report`
- `relationship_report`
- `drift_report`
- `leakage_report`
- `preprocessing_report`
- `feature_report`
- `model_report`
- `error_report`

Each report returns a passive report object with `summary`, `sections`, `warnings`,
`actions` (also exposed as `suggested_actions`), `limitations`, `to_markdown()`, and `save()`.

## Read-only contract

This package is diagnostic only. It does not clean, impute, encode, scale, drop, rename,
reorder, or otherwise transform the input data. It does not select or remove features,
choose a preprocessing strategy, or execute suggested actions. It may calculate diagnostic
statistics and, in model/feature reports, fit temporary estimator clones for evaluation;
these operations do not alter the caller's input DataFrames or Series. Every suggested
action is explanatory text for the data scientist to assess and carry out independently.

- **Evidence first:** findings should include the measurement or comparison behind them.
- **Human decision required:** recommendations are options, not commands.
- **Limitations matter:** statistical tests and heuristics are reported with their caveats.
- **No silent edits:** reports never mutate the analyzed dataset.

The only file-writing operation is `report.save(path)`, which writes the report artifact,
not the analyzed dataset.

## Project structure

```text
src/ibrahim_ds/          Installable Python package
src/ibrahim_ds/reports/  Public report implementations
tests/                   Synthetic and smoke tests
pyproject.toml           Package configuration
requirements.txt         Development dependencies
```

Run the tests:

```bash
python -m pytest -q
```
