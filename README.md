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

Each report returns a `Report` object with `summary`, `sections`, `warnings`,
`actions`, `to_markdown()`, and `save()`.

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
