"""Optional experiment tracking: MLflow (local file store by default) and Weights & Biases."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from sentinelx.core.config import REPO_ROOT, ExperimentConfig
from sentinelx.core.logging import get_logger

log = get_logger(__name__)


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            out[key] = float(v)
        elif isinstance(v, dict):
            out.update(_flatten(v, key + "."))
    return out


def log_to_mlflow(cfg: ExperimentConfig, payload: dict[str, Any], out_dir: Path) -> None:
    try:
        import mlflow
    except ImportError:
        log.warning("mlflow not installed; skipping tracking")
        return
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"file://{REPO_ROOT / 'mlruns'}"))
    mlflow.set_experiment(f"sentinelx-{cfg.experiment_id}")
    with mlflow.start_run(run_name=out_dir.name):
        mlflow.log_params({"seed": cfg.seed, "models": ",".join(cfg.models), **{
            k: str(v)[:250] for k, v in cfg.params.items()}})
        metrics = _flatten(payload.get("headline", {}))
        if metrics:
            mlflow.log_metrics({k.replace("@", "_at_"): v for k, v in metrics.items()})
        mlflow.log_artifact(str(out_dir / "results.json"))
    if os.getenv("WANDB_API_KEY"):
        try:
            import wandb

            run = wandb.init(project="sentinelx", name=out_dir.name, config=cfg.model_dump())
            run.log(_flatten(payload.get("headline", {})))
            run.finish()
        except ImportError:
            log.warning("WANDB_API_KEY set but wandb not installed")
