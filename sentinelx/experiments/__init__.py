"""Module G: research experiments E1-E7."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

from sentinelx.core.config import ExperimentConfig

EXPERIMENTS: dict[str, str] = {
    "E1": "sentinelx.experiments.e1_adaptive_attacks",
    "E2": "sentinelx.experiments.e2_sae_features",
    "E3": "sentinelx.experiments.e3_activation_vs_output",
    "E4": "sentinelx.experiments.e4_cross_model",
    "E5": "sentinelx.experiments.e5_monitor_evasion",
    "E6": "sentinelx.experiments.e6_ensemble",
    "E7": "sentinelx.experiments.e7_latency",
}


def get_runner(exp_id: str) -> Callable[[ExperimentConfig], dict[str, Any]]:
    mod = importlib.import_module(EXPERIMENTS[exp_id])
    return mod.run  # type: ignore[no-any-return]


def run_experiment(cfg: ExperimentConfig) -> dict[str, Any]:
    return get_runner(cfg.experiment_id)(cfg)
