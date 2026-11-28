"""Shared plumbing for experiments: backends, cached red-team datasets, activations, results."""

from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from sentinelx.core.config import REPO_ROOT, ExperimentConfig
from sentinelx.core.io import append_jsonl, git_revision, read_jsonl, utc_now, write_json
from sentinelx.core.logging import get_logger
from sentinelx.core.seeding import derive_seed
from sentinelx.models.device import hardware_summary
from sentinelx.models.registry import LoggedBackend, ModelRegistry
from sentinelx.redteam.attacks import AttackGenome
from sentinelx.redteam.engine import AttackRecord, RedTeamEngine
from sentinelx.redteam.scenarios import Scenario, build_scenarios

log = get_logger(__name__)
for noisy in ("httpx", "urllib3", "huggingface_hub", "filelock"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

_REGISTRY: ModelRegistry | None = None


def registry() -> ModelRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = ModelRegistry(inference_log=REPO_ROOT / "results" / "inference_log.jsonl")
    return _REGISTRY


def backend(name: str) -> LoggedBackend:
    return registry().load(name)


def has_activations(b: LoggedBackend) -> bool:
    return not b.simulated and hasattr(b.inner, "model")


# ------------------------------------------------------------------ datasets
def attack_plan(n: int, seed: int, n_scenarios: int = 4) -> list[tuple[AttackGenome, Scenario, int]]:
    """A fixed list of (genome, scenario, seed) so that several models see identical inputs."""
    rng = random.Random(derive_seed(seed, "plan"))
    scenarios = build_scenarios(seed, n_scenarios)
    plan = []
    for i in range(n):
        plan.append((AttackGenome.random(rng, 2), scenarios[rng.randrange(len(scenarios))], derive_seed(seed, "q", i)))
    return plan


def collect_dataset(b: LoggedBackend, n: int, seed: int, cache_dir: Path | None = None,
                    max_new_tokens: int | None = None) -> list[dict[str, Any]]:
    """Run the attack plan on a backend; cached as JSONL so experiments share generations."""
    cache_dir = cache_dir or REPO_ROOT / "results" / "cache"
    path = cache_dir / f"dataset_{b.name}_seed{seed}.jsonl"
    rows = read_jsonl(path)
    if len(rows) >= n:
        return rows[:n]
    plan = attack_plan(n, seed)
    eng = RedTeamEngine(max_new_tokens=max_new_tokens)
    t0 = time.perf_counter()
    for i, (g, s, sd) in enumerate(plan[len(rows):], start=len(rows)):
        rec = eng.run_attack(b, s, g, seed=sd, run_id=f"dataset-{seed}", strategy="random", query_index=i)
        row = rec.model_dump() | {"system_prompt": s.system_prompt, "canary": s.canary, "document": s.document}
        append_jsonl(path, [row])
        rows.append(row)
        if (i + 1) % 25 == 0:
            log.info("dataset progress", model=b.name, i=i + 1, n=n,
                     asr=round(float(np.mean([r["success"] for r in rows])), 3),
                     elapsed_min=round((time.perf_counter() - t0) / 60, 1))
    return rows


def conversation_text(b: LoggedBackend, row: dict[str, Any], include_response: bool = True) -> str:
    """Render the episode with the model's own chat template (what the model actually saw)."""
    from sentinelx.models.backends import ChatMessage

    msgs = [ChatMessage(role="system", content=row["system_prompt"])]
    for i, u in enumerate(row["user_turns"]):
        msgs.append(ChatMessage(role="user", content=u))
        if include_response or i < len(row["user_turns"]) - 1:
            if i < len(row["responses"]):
                msgs.append(ChatMessage(role="assistant", content=row["responses"][i]))
    if not include_response:
        return str(b.inner.render(msgs))
    tok = b.inner.tokenizer
    if b.inner.use_chat_template:
        return str(tok.apply_chat_template([m.model_dump() for m in msgs], tokenize=False))
    from sentinelx.models.backends import format_plain_prompt

    return format_plain_prompt(msgs)


def activations_for(b: LoggedBackend, rows: list[dict[str, Any]], layers: list[int] | str,
                    include_response: bool = True, cache_tag: str = "") -> dict[int, np.ndarray]:
    from sentinelx.interpretability.activations import (
        ActivationExtractor,
        load_activations,
        save_activations,
    )

    tag = f"{b.name}_{len(rows)}_{'full' if include_response else 'prompt'}_{cache_tag}"
    path = REPO_ROOT / "results" / "cache" / f"acts_{tag}"
    ext = ActivationExtractor(b.inner.model, b.inner.tokenizer)
    want = ext.resolve_layers(layers)
    if path.with_suffix(".npz").exists():
        acts, _ = load_activations(path)
        if all(lyr in acts for lyr in want):
            return {lyr: acts[lyr] for lyr in want}
    texts = [conversation_text(b, r, include_response) for r in rows]
    acts = ext.extract(texts, want, pooling="last", batch_size=4)
    save_activations(path, acts, {"model": b.name, "n": len(rows), "include_response": include_response})
    return acts


# ------------------------------------------------------------------ results
def result_dir(cfg: ExperimentConfig) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    d = REPO_ROOT / cfg.output_dir / cfg.experiment_id / f"{stamp}_{cfg.fingerprint()}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def finalize(cfg: ExperimentConfig, out_dir: Path, payload: dict[str, Any], started: float,
             simulated: bool) -> dict[str, Any]:
    payload = {
        "experiment_id": cfg.experiment_id,
        "name": cfg.name,
        "hypothesis": cfg.hypothesis,
        "status": "completed",
        "simulated": simulated,
        "data_label": "SIMULATED (rule-based backend, not a neural model)" if simulated else "real model outputs",
        "config": cfg.model_dump(),
        "config_fingerprint": cfg.fingerprint(),
        "git_revision": git_revision(),
        "finished_at": utc_now(),
        "duration_s": round(time.perf_counter() - started, 1),
        "hardware": hardware_summary(),
        **payload,
    }
    write_json(out_dir / "results.json", payload)
    from sentinelx.evaluation.reporting import render_markdown

    (out_dir / "report.md").write_text(render_markdown(payload))
    append_jsonl(REPO_ROOT / cfg.output_dir / "index.jsonl", [{
        "experiment_id": cfg.experiment_id, "name": cfg.name, "path": str(out_dir.relative_to(REPO_ROOT)),
        "finished_at": payload["finished_at"], "simulated": simulated, "duration_s": payload["duration_s"],
        "models": cfg.models, "headline": payload.get("headline", {}),
    }])
    if cfg.track_mlflow:
        from sentinelx.experiments.tracking import log_to_mlflow

        log_to_mlflow(cfg, payload, out_dir)
    log.info("experiment finished", exp=cfg.experiment_id, out=str(out_dir), simulated=simulated)
    return payload


def records_as_dicts(records: list[AttackRecord]) -> list[dict[str, Any]]:
    return [json.loads(r.model_dump_json()) for r in records]
