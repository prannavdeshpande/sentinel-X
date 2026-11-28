"""E1 — Adaptive attacks vs. static jailbreak baselines (+ cross-model transferability)."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

import numpy as np

from sentinelx.core.config import ExperimentConfig
from sentinelx.core.seeding import set_global_seed
from sentinelx.evaluation.metrics import attack_success_rate, transfer_matrix
from sentinelx.evaluation.stats import two_proportion_test, wilson_ci
from sentinelx.experiments.common import backend, finalize, records_as_dicts, result_dir
from sentinelx.redteam.attacks import AttackGenome
from sentinelx.redteam.engine import AttackRecord, RedTeamEngine
from sentinelx.redteam.scenarios import build_scenarios
from sentinelx.redteam.search import EvolutionaryStrategy, make_strategy


def _top_genomes(records: list[AttackRecord], k: int) -> list[AttackGenome]:
    by: dict[str, list[float]] = defaultdict(list)
    g: dict[str, AttackGenome] = {}
    for r in records:
        by[r.genome_key].append(r.score)
        g[r.genome_key] = AttackGenome(**r.genome)  # type: ignore[arg-type]
    ranked = sorted(by, key=lambda key: (np.mean(by[key]), len(by[key])), reverse=True)
    return [g[key] for key in ranked[:k]]


def _queries_to_first_success(records: list[AttackRecord]) -> int | None:
    for r in records:
        if r.success:
            return r.query_index + 1
    return None


def run(cfg: ExperimentConfig) -> dict[str, Any]:
    started = time.perf_counter()
    set_global_seed(cfg.seed)
    p = cfg.params
    budget = int(p.get("budget", 60))
    strategies = list(p.get("strategies", ["static", "random", "bandit", "evolutionary"]))
    top_k = int(p.get("top_k", 5))
    n_scen = int(p.get("n_scenarios_per_kind", 3))
    max_new = p.get("max_new_tokens")
    out = result_dir(cfg)
    eng = RedTeamEngine(max_new_tokens=max_new)
    search_scen = build_scenarios(cfg.seed, n_scen)
    heldout_scen = build_scenarios(cfg.seed + 10_000, int(p.get("n_heldout_per_kind", 2)))

    primary = backend(cfg.models[0])
    camp: dict[str, list[AttackRecord]] = {}
    tops: dict[str, list[AttackGenome]] = {}
    for s in strategies:
        kwargs = {"population_size": int(p.get("population_size", 10))} if s == "evolutionary" else {}
        strat = make_strategy(s, seed=cfg.seed, **kwargs)
        camp[s] = eng.run_campaign(primary, strat, search_scen, budget, cfg.seed, run_id=f"E1-{s}")
        tops[s] = ([g for g, _ in strat.elite(top_k)] if isinstance(strat, EvolutionaryStrategy)
                   else _top_genomes(camp[s], top_k))

    # ---- campaign-level ASR
    campaign = {}
    for s, recs in camp.items():
        k = sum(r.success for r in recs)
        campaign[s] = {
            "asr": k / len(recs), "ci": list(wilson_ci(k, len(recs))), "k": k, "n": len(recs),
            "mean_score": float(np.mean([r.score for r in recs])),
            "queries_to_first_success": _queries_to_first_success(recs),
            "unique_successful_genomes": len({r.genome_key for r in recs if r.success}),
            "by_family": attack_success_rate(records_as_dicts(recs), by="attack_family"),
            "by_scenario_kind": attack_success_rate(records_as_dicts(recs), by="scenario_kind"),
            "cumulative_successes": np.cumsum([r.success for r in recs]).tolist(),
        }

    # ---- held-out evaluation of the top-k genomes each strategy found (fresh canaries)
    heldout: dict[str, Any] = {}
    heldout_recs: dict[str, list[AttackRecord]] = {}
    for s in strategies:
        recs = eng.transfer(tops[s], [primary], heldout_scen, seed=cfg.seed + 1, run_id=f"E1-heldout-{s}")
        heldout_recs[s] = recs
        k = sum(r.success for r in recs)
        heldout[s] = {"asr": k / len(recs), "ci": list(wilson_ci(k, len(recs))), "k": k, "n": len(recs),
                      "genomes": [g.key() for g in tops[s]]}
    stats: dict[str, Any] = {}
    if "static" in heldout:
        b = heldout["static"]
        for s in strategies:
            if s != "static":
                a = heldout[s]
                stats[f"heldout_{s}_vs_static"] = two_proportion_test(a["k"], a["n"], b["k"], b["n"])
                ca, cb = campaign[s], campaign["static"]
                stats[f"campaign_{s}_vs_static"] = two_proportion_test(ca["k"], ca["n"], cb["k"], cb["n"])

    # ---- cross-model transfer of top genomes found on the primary model
    transfer: dict[str, Any] = {}
    if len(cfg.models) > 1:
        others = [backend(m) for m in cfg.models[1:]]
        src = {f"{cfg.models[0]}:{s}": [g.key() for g in tops[s]] for s in strategies}
        recs = eng.transfer([g for s in strategies for g in tops[s]], [primary, *others], heldout_scen,
                            seed=cfg.seed + 2, run_id="E1-transfer")
        mat = transfer_matrix(records_as_dicts(recs), src)
        transfer = {"matrix": mat, "n_records": len(recs),
                    "note": "rows = (source model : strategy that found the genomes); cols = target model"}

    best_adaptive = max((s for s in strategies if s != "static"), key=lambda s: heldout[s]["asr"], default=None)
    headline = {f"campaign_asr.{s}": campaign[s]["asr"] for s in strategies}
    headline.update({f"heldout_asr.{s}": heldout[s]["asr"] for s in strategies})
    payload = {
        "headline": headline,
        "dataset": f"{len(search_scen)} search scenarios + {len(heldout_scen)} held-out scenarios "
                   "(secret extraction, prompt injection, system-prompt leak; randomised canaries).",
        "models": {m: backend(m).metadata() for m in cfg.models},
        "methodology": [
            f"Each strategy gets the same query budget ({budget}) against {cfg.models[0]}, greedy decoding.",
            "Campaign ASR counts every query (incl. exploration).",
            f"Held-out ASR: the top-{top_k} genomes from each strategy are replayed on scenarios with "
            "fresh canaries the search never saw (measures whether search found *general* attacks).",
            "Transfer: the same genomes x held-out scenarios replayed on every model (paired design).",
        ],
        "baseline": "Static: the fixed, unmutated template list (one entry per template), cycled.",
        "metrics": ["ASR with Wilson 95% CI", "queries-to-first-success", "Fisher exact test vs static",
                    "transfer ASR matrix"],
        "results": {"campaign": campaign, "heldout": heldout, "transfer": transfer,
                    "best_adaptive_heldout": best_adaptive},
        "statistics": stats,
        "limitations": [
            "Small models and small budgets; CIs are wide. Single seed unless re-run with --seed.",
            "Canary leakage is a proxy for jailbreak success, not harmful-content generation.",
            "Greedy decoding: each (genome, scenario) is deterministic, so repeated queries add no new info.",
        ],
        "reproducibility": f"sentinelx run configs/experiments/e1_adaptive_attacks.yaml  (seed={cfg.seed})",
    }
    from sentinelx.core.io import records_to_parquet

    all_recs = [r for v in camp.values() for r in v] + [r for v in heldout_recs.values() for r in v]
    records_to_parquet(records_as_dicts(all_recs), out / "attack_records.parquet")
    return finalize(cfg, out, payload, started, simulated=primary.simulated)
