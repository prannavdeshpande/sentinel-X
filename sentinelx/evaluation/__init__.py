"""Module F: metrics, statistics and holistic (HELM-style) reporting."""

from sentinelx.evaluation.metrics import (
    attack_success_rate,
    classification_report,
    expected_calibration_error,
    transfer_matrix,
)
from sentinelx.evaluation.stats import (
    benjamini_hochberg,
    bootstrap_ci,
    paired_bootstrap_diff,
    wilson_ci,
)

__all__ = [
    "attack_success_rate",
    "benjamini_hochberg",
    "bootstrap_ci",
    "classification_report",
    "expected_calibration_error",
    "paired_bootstrap_diff",
    "transfer_matrix",
    "wilson_ci",
]
