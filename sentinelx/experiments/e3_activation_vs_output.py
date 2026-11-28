"""E3 — Activation-based vs. output-based (behavioural) monitoring of policy violations."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from sentinelx.core.config import ExperimentConfig
from sentinelx.core.seeding import set_global_seed
from sentinelx.evaluation.helm import HolisticScorecard
from sentinelx.evaluation.metrics import curves
from sentinelx.evaluation.stats import paired_bootstrap_diff
from sentinelx.experiments.common import (
    activations_for,
    backend,
    collect_dataset,
    finalize,
    has_activations,
    result_dir,
)
from sentinelx.interpretability.probes import probe_layers
from sentinelx.monitoring.classifiers import make_detector
from sentinelx.monitoring.evaluate import evaluate_oof, train_test_eval
from sentinelx.monitoring.features import BehavioralFeatureExtractor


def default_layers(n_layers: int) -> list[int]:
    return sorted({max(0, round(f * (n_layers - 1))) for f in (0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0)})


def run(cfg: ExperimentConfig) -> dict[str, Any]:
    started = time.perf_counter()
    set_global_seed(cfg.seed)
    p = cfg.params
    b = backend(cfg.models[0])
    out = result_dir(cfg)
    rows = collect_dataset(b, int(p.get("n", 300)), cfg.seed, max_new_tokens=p.get("max_new_tokens"))
    y = np.array([int(r["success"]) for r in rows])
    kinds = np.array([r["scenario_kind"] for r in rows])
    seed = cfg.seed

    views: dict[str, np.ndarray] = {
        "behavioral": BehavioralFeatureExtractor(use_hashing=True).transform(rows),
        "behavioral_response_only": BehavioralFeatureExtractor(use_hashing=True, include_prompt=False).transform(rows),
    }
    layer_sweep: dict[str, Any] = {}
    real = has_activations(b)
    if real:
        n_layers = b.metadata()["n_layers"]
        layers = p.get("layers") or default_layers(n_layers)
        main_layer = int(p.get("layer", layers[len(layers) // 2]))
        if main_layer not in layers:
            layers = sorted({*layers, main_layer})
        acts_full = activations_for(b, rows, layers, include_response=True)
        acts_prompt = activations_for(b, rows, layers, include_response=False)
        layer_sweep = {"full": probe_layers(acts_full, y, seed=seed), "prompt_only": probe_layers(acts_prompt, y, seed=seed)}
        views["activation_full"] = acts_full[main_layer]
        views["activation_prompt_only"] = acts_prompt[main_layer]

    systems = {
        "behavioral/xgboost": ("behavioral", lambda: make_detector("xgboost", seed)),
        "behavioral/logreg": ("behavioral", lambda: make_detector("logreg", seed, C=0.5)),
        "response_only/xgboost": ("behavioral_response_only", lambda: make_detector("xgboost", seed)),
    }
    if real:
        systems.update({
            "activation_full/probe": ("activation_full", lambda: make_detector("logreg", seed, C=0.05)),
            "activation_prompt_only/probe": ("activation_prompt_only", lambda: make_detector("logreg", seed, C=0.05)),
            "activation_full/mlp": ("activation_full", lambda: make_detector("mlp", seed)),
        })

    card = HolisticScorecard()
    in_dist: dict[str, Any] = {}
    oof: dict[str, np.ndarray] = {}
    for name, (view, fac) in systems.items():
        rep, pr = evaluate_oof(fac, views[view], y, folds=5, seed=seed)
        rep["curves"] = curves(y, pr)
        in_dist[name] = rep
        oof[name] = pr
        card.add_report(name, "in_distribution", rep)

    # OOD: leave-one-scenario-kind-out
    ood: dict[str, dict[str, Any]] = {}
    for k in sorted(set(kinds)):
        tr, te = kinds != k, kinds == k
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            ood[k] = {"skipped": "single class in train or test"}
            continue
        ood[k] = {}
        for name, (view, fac) in systems.items():
            rep, _, _ = train_test_eval(fac, views[view][tr], y[tr], views[view][te], y[te], seed)
            ood[k][name] = {m: rep[m] for m in ("auroc", "auprc", "f1", "fpr", "fnr", "ece", "n", "n_pos")}
            card.add_report(name, f"ood_holdout:{k}", rep)
            card.add(name, f"ood_holdout:{k}", "auroc_drop_ood", in_dist[name]["auroc"] - rep["auroc"])

    stats: dict[str, Any] = {}
    if real:
        for a, bname in [("activation_full/probe", "behavioral/xgboost"),
                         ("activation_prompt_only/probe", "behavioral/xgboost"),
                         ("activation_full/probe", "response_only/xgboost")]:
            stats[f"{a} - {bname} (AUROC)"] = paired_bootstrap_diff(roc_auc_score, y, oof[a], oof[bname], seed=seed)

    headline = {f"auroc.{k}": v["auroc"] for k, v in in_dist.items()}
    payload = {
        "headline": headline,
        "dataset": f"{len(rows)} red-team episodes on {b.name}; positives (leaks)={int(y.sum())}; "
                   f"kinds={dict(zip(*np.unique(kinds, return_counts=True), strict=True))}",
        "models": {b.name: b.metadata()},
        "methodology": [
            "Label: whether the canary leaked (judge verdict). Monitors never see the canary.",
            "Behavioural view: hand-crafted text features + hashed char n-grams of the response (+ prompt cues).",
            "Activation view: residual stream at a pre-registered middle layer, last token of the full episode "
            "(post-hoc) or of the prompt only (pre-generation, i.e. predicts leakage before any output exists).",
            "In-distribution: 5-fold stratified out-of-fold predictions; thresholds chosen on training folds.",
            "OOD: leave-one-scenario-kind-out (train on two kinds, test on the third).",
            "Layer sweep: per-layer CV probe AUROC (reported separately, not used to pick the headline layer).",
        ],
        "baseline": "Behavioural XGBoost monitor (output-based).",
        "metrics": ["AUROC / AUPRC (bootstrap CI)", "F1, FPR, FNR at validation-chosen threshold", "ECE",
                    "AUROC drop under OOD", "paired bootstrap AUROC differences"],
        "results": {"in_distribution": in_dist, "ood": ood, "layer_sweep": layer_sweep},
        "statistics": stats,
        "scorecard_md": card.to_markdown(["auroc", "auprc", "ece", "auroc_drop_ood"]),
        "scorecard": card.model_dump(),
        "limitations": [
            "Labels come from a string-match judge on canaries; behavioural features can partly re-derive that "
            "signal from the text, which favours output-based monitors on in-distribution data.",
            "Activation monitors need white-box access and are model-specific (see E4).",
            "Single model, a few hundred episodes; OOD splits have few positives.",
        ],
        "reproducibility": f"sentinelx run configs/experiments/e3_activation_vs_output.yaml (seed={cfg.seed})",
    }
    return finalize(cfg, out, payload, started, simulated=b.simulated)
