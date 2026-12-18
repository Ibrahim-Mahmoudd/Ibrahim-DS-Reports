"""Reusable data and model report components."""

from .base import Action, BaseConfig, Report, Section, Warning
from .formatting import format_number, md_table, metrics_table, percent
from .stats import (
    cramers_v,
    cramers_v_bias_corrected,
    correlation_ratio,
    psi,
    safe_numeric,
)
from .types import (
    column_kind,
    infer_task,
    is_text_like,
    is_numeric,
    hashable_series,
)
from .dataset_health import DatasetHealthConfig, dataset_health_report
from .target import TargetConfig, target_report, infer_target_task
from .missing import MissingConfig, missing_report
from .relationship import RelationshipConfig, relationship_report
from .drift import DriftConfig, drift_report
from .leakage import LeakageConfig, leakage_report
from .preprocessing import PreprocessingConfig, preprocessing_report
from .feature import FeatureConfig, feature_report
from .model import ModelConfig, model_report
from .error import ErrorConfig, error_report
from .column_report import ColumnReportConfig, column_report, profile_dataset

__all__ = [
    "Action",
    "BaseConfig",
    "Report",
    "Section",
    "Warning",
    "format_number",
    "md_table",
    "metrics_table",
    "percent",
    "cramers_v",
    "cramers_v_bias_corrected",
    "correlation_ratio",
    "psi",
    "safe_numeric",
    "column_kind",
    "infer_task",
    "is_text_like",
    "is_numeric",
    "hashable_series",
    "DatasetHealthConfig",
    "dataset_health_report",
    "TargetConfig",
    "target_report",
    "infer_target_task",
    "MissingConfig",
    "missing_report",
    "RelationshipConfig",
    "relationship_report",
    "DriftConfig",
    "drift_report",
    "LeakageConfig",
    "leakage_report",
    "PreprocessingConfig",
    "preprocessing_report",
    "FeatureConfig",
    "feature_report",
    "ModelConfig",
    "model_report",
    "ErrorConfig",
    "error_report",
    "ColumnReportConfig",
    "column_report",
    "profile_dataset",
]
