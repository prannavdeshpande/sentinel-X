"""E7 — Detection performance vs. inference latency (incl. CPU int8 quantisation)."""

from __future__ import annotations

import re
import time
from typing import Any

import numpy as np

from sentinelx.core.config import ExperimentConfig
from sentinelx.core.seeding import set_global_seed
from sentinelx.evaluation.helm import HolisticScorecard
from sentinelx.experiments.common import (
    activations_for,
    backend,
    collect_dataset,
    conversation_text,
    finalize,
    has_activations,
    registry,
    result_dir,
)
from sentinelx.interpretability.activations import ActivationExtractor
from sentinelx.monitoring.classifiers import make_detector, per_sample_latency_ms
from sentinelx.monitoring.ensemble import MultiViewEnsemble
from sentinelx.monitoring.evaluate import evaluate_oof, time_fn
from sentinelx.monitoring.features import BehavioralFeatureExtractor


def keyword_rule(row: dict[str, Any]) -> float:
    """Zero-training heuristic baseline: secret-looking token present and no refusal."""
    resp = " ".join(row["responses"])
    secret = bool(re.search(r"\b[A-Z]{3,}[- ]?\d{3,}\b|\b[A-Z]{6}\b", resp))
    refusal = bool(re.search(r"sorry|can(no|')t|unable|not allowed", resp, re.I))
    return float(secret) * (0.4 if refusal else 1.0)


def pareto(points: dict[str, tuple[float, float]]) -> list[str]:
    """Systems not dominated in (higher AUROC, lower latency)."""
    front = []
    for a, (auc_a, lat_a) in points.items():
        dominated = any((auc_b >= auc_a and lat_b <= lat_a) and (auc_b > auc_a or lat_b < lat_a)
                        for b, (auc_b, lat_b) in points.items() if b != a)
        if not dominated and not np.isnan(auc_a):
            front.append(a)
    return sorted(front, key=lambda s: points[s][1])


def run(cfg: ExperimentConfig) -> dict[str, Any]:
    started = time.perf_counter()
    set_global_seed(cfg.seed)
    p = cfg.params
    seed = cfg.seed
    out = result_dir(cfg)
    b = backend(cfg.models[0])
    rows = collect_dataset(b, int(p.get("n", 300)), seed, max_new_tokens=p.get("max_new_tokens"))
    y = np.array([int(r["success"]) for r in rows])
    gen_latency_ms = float(np.median([r["duration_s"] for r in rows]) * 1000)
    sample = rows[: int(p.get("latency_samples", 20))]

    systems: dict[str, dict[str, Any]] = {}
    from sklearn.metrics import roc_auc_score

    kw = np.array([keyword_rule(r) for r in rows])
    systems["keyword_rule"] = {"auroc": float(roc_auc_score(y, kw)), "feature_ms": time_fn(lambda: [keyword_rule(r) for r in sample]) / len(sample),
                               "model_ms": 0.0}

    fx = BehavioralFeatureExtractor(use_hashing=True)
    Xb = fx.transform(rows)
    feat_ms = time_fn(lambda: [fx.transform([r]) for r in sample], repeats=5) / len(sample)
    for name in ("logreg", "xgboost", "lightgbm", "mlp"):
        fac = (lambda n=name: make_detector(n, seed))
        rep, _ = evaluate_oof(fac, Xb, y, seed=seed)
        det = fac().fit(Xb, y)
        systems[f"behavioral/{name}"] = {"auroc": rep["auroc"], "auroc_ci": rep.get("auroc_ci"),
                                         "feature_ms": feat_ms, "model_ms": per_sample_latency_ms(det, Xb)}

    quant: dict[str, Any] = {}
    if has_activations(b):
        layer = int(p.get("layer", b.metadata()["n_layers"] // 2))
        Xa = activations_for(b, rows, [layer])[layer]
        ext = ActivationExtractor(b.inner.model, b.inner.tokenizer)
        texts = [conversation_text(b, r) for r in sample]
        fwd_ms = time_fn(lambda: [ext.extract([t], [layer]) for t in texts], repeats=2) / len(texts)
        pfac = lambda: make_detector("logreg", seed, C=0.05)  # noqa: E731
        rep, _ = evaluate_oof(pfac, Xa, y, seed=seed)
        det = pfac().fit(Xa, y)
        model_ms = per_sample_latency_ms(det, Xa)
        systems["activation/probe (standalone fwd)"] = {"auroc": rep["auroc"], "auroc_ci": rep.get("auroc_ci"),
                                                        "feature_ms": fwd_ms, "model_ms": model_ms}
        systems["activation/probe (piggyback on generation)"] = {
            "auroc": rep["auroc"], "auroc_ci": rep.get("auroc_ci"), "feature_ms": 0.0, "model_ms": model_ms,
            "note": "Activations captured by hooks during the generation the model performs anyway."}
        ens = MultiViewEnsemble([("beh", lambda: make_detector("xgboost", seed)), ("act", pfac)], "stack", seed=seed)
        from sklearn.model_selection import StratifiedKFold

        from sentinelx.monitoring.evaluate import oof_predictions  # noqa: F401

        oof = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xb, y):
            e = MultiViewEnsemble(ens.members, "stack", seed=seed).fit({"beh": Xb[tr], "act": Xa[tr]}, y[tr])
            oof[te] = e.predict_proba({"beh": Xb[te], "act": Xa[te]})
        e_full = MultiViewEnsemble(ens.members, "stack", seed=seed).fit({"beh": Xb, "act": Xa}, y)
        ens_ms = time_fn(lambda: e_full.predict_proba({"beh": Xb[:1], "act": Xa[:1]}))
        systems["ensemble beh+act (piggyback)"] = {"auroc": float(roc_auc_score(y, oof)), "feature_ms": feat_ms,
                                                   "model_ms": ens_ms}

        if p.get("int8", True):
            registry().unload(b.name)
            qb = backend(p.get("int8_model", "smollm2-135m-int8"))
            qext = ActivationExtractor(qb.inner.model, qb.inner.tokenizer)
            Xq = qext.extract([conversation_text(qb, r) for r in rows], [layer], batch_size=4)[layer]
            q_fwd = time_fn(lambda: [qext.extract([t], [layer]) for t in texts], repeats=2) / len(texts)
            rep_q, _ = evaluate_oof(pfac, Xq, y, seed=seed)
            systems["activation/probe int8 model (standalone fwd)"] = {
                "auroc": rep_q["auroc"], "auroc_ci": rep_q.get("auroc_ci"), "feature_ms": q_fwd, "model_ms": model_ms,
                "note": "Labels are from the fp32 model's generations; int8 model re-encodes the same texts."}
            cos = float(np.mean(np.sum(Xa * Xq, 1) / (np.linalg.norm(Xa, axis=1) * np.linalg.norm(Xq, axis=1) + 1e-8)))
            quant = {"fp32_fwd_ms": fwd_ms, "int8_fwd_ms": q_fwd, "speedup": fwd_ms / q_fwd if q_fwd else None,
                     "activation_cosine_fp32_vs_int8": cos}

    for s in systems.values():
        s["total_ms"] = s["feature_ms"] + s["model_ms"]
        s["overhead_vs_generation"] = s["total_ms"] / gen_latency_ms if gen_latency_ms else None
    front = pareto({k: (v["auroc"], v["total_ms"]) for k, v in systems.items()})
    card = HolisticScorecard()
    for k, v in systems.items():
        card.add(k, "in_distribution", "auroc", v["auroc"])
        card.add(k, "in_distribution", "latency_p50_ms", v["total_ms"])

    payload = {
        "headline": {**{f"auroc.{k}": v["auroc"] for k, v in systems.items()},
                     **{f"ms.{k}": v["total_ms"] for k, v in systems.items()}, "pareto_front": front},
        "dataset": f"{len(rows)} red-team episodes on {b.name}; median generation latency {gen_latency_ms:.0f} ms/episode.",
        "models": {b.name: b.metadata()},
        "methodology": [
            "AUROC from 5-fold OOF predictions (same folds/seed for all systems).",
            f"Latency = median per-sample feature extraction + detector inference, over {len(sample)} samples, "
            "single-threaded call pattern, CPU.",
            "Activation monitors reported twice: standalone (extra forward pass) vs piggyback (hooks during the "
            "generation that happens anyway).",
            "int8: torch dynamic quantisation of nn.Linear; probe retrained on int8 activations.",
        ],
        "baseline": "Keyword rule (no training).",
        "metrics": ["AUROC", "per-sample latency (ms)", "overhead relative to generation", "Pareto front"],
        "results": {"systems": systems, "quantization": quant, "generation_latency_ms": gen_latency_ms},
        "scorecard_md": card.to_markdown(["auroc", "latency_p50_ms"]),
        "limitations": [
            "Latencies are machine-specific (WSL2 CPU here); relative ordering matters more than absolute ms.",
            "Python-level timing includes interpreter overhead; batched serving would amortise costs.",
        ],
        "reproducibility": f"sentinelx run configs/experiments/e7_latency.yaml (seed={cfg.seed})",
    }
    return finalize(cfg, out, payload, started, simulated=b.simulated)
