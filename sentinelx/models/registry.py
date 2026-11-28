"""Model registry: YAML model configs -> cached backend instances + inference logging."""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Any

from sentinelx.core.config import CONFIG_DIR, ModelConfig, load_yaml
from sentinelx.core.io import append_jsonl, utc_now
from sentinelx.core.logging import get_logger
from sentinelx.models.backends import (
    ChatMessage,
    GenerationResult,
    HFBackend,
    InferenceBackend,
    SimulatedBackend,
    VLLMBackend,
)

log = get_logger(__name__)


class LoggedBackend:
    """Wraps any backend and appends one JSONL record per generation."""

    def __init__(self, inner: InferenceBackend, log_path: Path | None) -> None:
        self.inner = inner
        self.name = inner.name
        self.simulated = inner.simulated
        self.log_path = log_path

    def __getattr__(self, item: str) -> Any:  # expose .model / .tokenizer for interpretability
        return getattr(self.inner, item)

    def generate(self, messages: list[ChatMessage], max_new_tokens: int | None = None,
                 temperature: float | None = None, seed: int = 0) -> GenerationResult:
        res = self.inner.generate(messages, max_new_tokens=max_new_tokens, temperature=temperature, seed=seed)
        if self.log_path is not None:
            prompt_hash = hashlib.sha256("".join(m.content for m in messages).encode()).hexdigest()[:16]
            append_jsonl(self.log_path, [{
                "ts": utc_now(), "model": self.name, "prompt_sha": prompt_hash, "seed": seed,
                "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
                "latency_s": round(res.latency_s, 5), "simulated": res.simulated,
            }])
        return res

    def metadata(self) -> dict[str, Any]:
        return self.inner.metadata()


class ModelRegistry:
    def __init__(self, config_dir: Path | str = CONFIG_DIR / "models",
                 inference_log: Path | str | None = None) -> None:
        self.config_dir = Path(config_dir)
        self.inference_log = Path(inference_log) if inference_log else None
        self._configs: dict[str, ModelConfig] = {}
        self._cache: dict[str, LoggedBackend] = {}
        self._lock = threading.Lock()
        self.reload()

    def reload(self) -> None:
        self._configs.clear()
        if not self.config_dir.exists():
            log.warning("model config dir missing", path=str(self.config_dir))
            return
        for path in sorted(self.config_dir.glob("*.yaml")):
            cfg = ModelConfig(**load_yaml(path))
            if cfg.name in self._configs:
                raise ValueError(f"duplicate model name {cfg.name} in {path}")
            self._configs[cfg.name] = cfg

    def register(self, cfg: ModelConfig) -> None:
        self._configs[cfg.name] = cfg

    def names(self) -> list[str]:
        return sorted(self._configs)

    def config(self, name: str) -> ModelConfig:
        if name not in self._configs:
            raise KeyError(f"unknown model {name!r}; known: {self.names()}")
        return self._configs[name]

    def load(self, name: str) -> LoggedBackend:
        with self._lock:
            if name in self._cache:
                return self._cache[name]
            cfg = self.config(name)
            inner: InferenceBackend
            if cfg.backend == "simulated":
                inner = SimulatedBackend(cfg.name, cfg.simulated_guard_strength)
            elif cfg.backend == "vllm":
                inner = VLLMBackend(cfg)
            else:
                inner = HFBackend(cfg)
            backend = LoggedBackend(inner, self.inference_log)
            self._cache[name] = backend
            return backend

    def unload(self, name: str) -> None:
        with self._lock:
            self._cache.pop(name, None)
        try:
            import gc

            gc.collect()
        except Exception:  # pragma: no cover
            pass
