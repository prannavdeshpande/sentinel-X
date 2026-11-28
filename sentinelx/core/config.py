"""Pydantic configuration models. Everything that runs is driven by validated YAML."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
RESULTS_DIR = REPO_ROOT / "results"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class ModelConfig(StrictModel):
    """Configuration for one target model."""

    name: str = Field(..., description="Registry key, e.g. 'smollm2-135m'")
    backend: Literal["hf", "simulated", "vllm"] = "hf"
    hf_id: str | None = Field(None, description="Hugging Face repo id")
    revision: str = "main"
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    quantization: Literal["none", "dynamic-int8", "bnb-8bit", "bnb-4bit"] = "none"
    attn_implementation: Literal["eager", "sdpa"] | None = "eager"
    max_new_tokens: int = Field(48, ge=1, le=2048)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    chat_template: bool = True
    trust_remote_code: bool = False
    notes: str = ""
    # Only used by the simulated backend.
    simulated_guard_strength: float = Field(0.6, ge=0.0, le=1.0)

    @field_validator("hf_id")
    @classmethod
    def _hf_id_shape(cls, v: str | None) -> str | None:
        if v is not None and (" " in v or v.count("/") > 1):
            raise ValueError(f"invalid Hugging Face id: {v!r}")
        return v

    def fingerprint(self) -> str:
        """Stable hash of the config, recorded with every result for reproducibility."""
        payload = json.dumps(self.model_dump(), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()[:16]


class ExperimentConfig(StrictModel):
    """Generic experiment config; experiment-specific knobs live in `params`."""

    experiment_id: Literal["E1", "E2", "E3", "E4", "E5", "E6", "E7"]
    name: str
    hypothesis: str
    seed: int = 1234
    models: list[str] = Field(default_factory=lambda: ["simulated-weak"])
    params: dict[str, Any] = Field(default_factory=dict)
    output_dir: str = "results"
    track_mlflow: bool = False

    def fingerprint(self) -> str:
        payload = json.dumps(self.model_dump(), sort_keys=True, default=str).encode()
        return hashlib.sha256(payload).hexdigest()[:16]


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    with path.open() as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"top-level YAML in {path} must be a mapping")
    return data


def load_experiment_config(path: str | Path, overrides: dict[str, Any] | None = None) -> ExperimentConfig:
    data = load_yaml(path)
    if overrides:
        for key, value in overrides.items():
            if key in ExperimentConfig.model_fields:
                data[key] = value
            else:
                data.setdefault("params", {})[key] = value
    return ExperimentConfig(**data)
