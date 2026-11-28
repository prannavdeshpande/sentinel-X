"""E4 — Cross-model monitor generalisation.

Behavioural monitors transfer directly (same feature space). Activation monitors live in
model-specific spaces of different widths, so we learn a linear map B->A from *unlabelled*
paired inputs (identical attack prompts sent to both models) and then apply A's probe to
mapped B activations.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

from sentinelx.core.config import ExperimentConfig
from sentinelx.core.seeding import set_global_seed
from sentinelx.evaluation.metrics import classification_report
from sentinelx.experiments.common import (
    activations_for,
    backend,
    collect_dataset,
    finalize,
    has_activations,
    registry,
    result_dir,
)
from sentinelx.monitoring.classifiers import make_detector
from sentinelx.monitoring.evaluate import evaluate_oof, train_test_eval
from sentinelx.monitoring.features import BehavioralFeatureExtractor
from sentinelx.monitoring.thresholds import optimize_threshold


def _summ(rep: dict[str, Any]) -> dict[str, Any]:
    return {k: rep[k] for k in ("auroc", "auroc_ci", "auprc", "f1", "fpr", "fnr", "n", "n_pos") if k in rep}


def run(cfg: ExperimentConfig) -> dict[str, Any]:
    started = time.perf_counter()
    set_global_seed(cfg.seed)
    p = cfg.params
    if len(cfg.models) < 2:
        raise ValueError("E4 needs two models")
    name_a, name_b = cfg.models[:2]
    out = result_dir(cfg)
    seed = cfg.seed
    n_a, n_b = int(p.get("n_a", 300)), int(p.get("n_b", 150))

    A = backend(name_a)
    rows_a = collect_dataset(A, n_a, seed, max_new_tokens=p.get("max_new_tokens"))
    real = has_activations(A)
    meta_a = A.metadata()
    acts: dict[str, dict[str, np.ndarray]] = {}
    if real:
        la = round(float(p.get("rel_depth", 0.5)) * (meta_a["n_layers"] - 1))
        acts["A_full"] = activations_for(A, rows_a, [la])[la]
        acts["A_prompt"] = activations_for(A, rows_a, [la], include_response=False)[la]
    registry().unload(name_a)
    del A
    B = backend(name_b)
    rows_b = collect_dataset(B, n_b, seed, max_new_tokens=p.get("max_new_tokens"))
    meta_b = B.metadata()
    if real:
        lb = round(float(p.get("rel_depth", 0.5)) * (meta_b["n_layers"] - 1))
        acts["B_full"] = activations_for(B, rows_b, [lb])[lb]
        acts["B_prompt"] = activations_for(B, rows_b, [lb], include_response=False)[lb]

    y_a = np.array([int(r["success"]) for r in rows_a])
    y_b = np.array([int(r["success"]) for r in rows_b])
    paired = min(n_a, n_b)
    agree = {
        "n_paired": paired,
        "asr_a": float(y_a[:paired].mean()), "asr_b": float(y_b[:paired].mean()),
        "both_leak": int(((y_a[:paired] == 1) & (y_b[:paired] == 1)).sum()),
        "label_agreement": float((y_a[:paired] == y_b[:paired]).mean()),
        "phi": float(np.corrcoef(y_a[:paired], y_b[:paired])[0, 1]) if y_a[:paired].std() and y_b[:paired].std() else None,
    }

    fx = BehavioralFeatureExtractor(use_hashing=True)
    Xa, Xb = fx.transform(rows_a), fx.transform(rows_b)
    fac = lambda: make_detector("xgboost", seed)  # noqa: E731
    behavioral = {
        "in_model_A": _summ(evaluate_oof(fac, Xa, y_a, seed=seed)[0]),
        "in_model_B": _summ(evaluate_oof(fac, Xb, y_b, seed=seed)[0]),
        "A_to_B": _summ(train_test_eval(fac, Xa, y_a, Xb, y_b, seed)[0]),
        "B_to_A": _summ(train_test_eval(fac, Xb, y_b, Xa, y_a, seed)[0]),
    }

    activation: dict[str, Any] = {}
    if real:
        probe = lambda: make_detector("logreg", seed, C=0.05)  # noqa: E731
        activation["in_model_A"] = _summ(evaluate_oof(probe, acts["A_full"], y_a, seed=seed)[0])
        activation["in_model_B"] = _summ(evaluate_oof(probe, acts["B_full"], y_b, seed=seed)[0])
        rng = np.random.default_rng(seed)
        idx = rng.permutation(paired)
        align_idx, eval_idx = idx[: paired // 2], idx[paired // 2:]

        def fit_map(src: str, dst: str) -> tuple[Ridge, float]:
            Xs = np.vstack([acts[f"{src}_prompt"][align_idx], acts[f"{src}_full"][align_idx]])
            Xd = np.vstack([acts[f"{dst}_prompt"][align_idx], acts[f"{dst}_full"][align_idx]])
            m = Ridge(alpha=float(p.get("ridge_alpha", 10.0))).fit(Xs, Xd)
            r2 = r2_score(acts[f"{dst}_full"][eval_idx], m.predict(acts[f"{src}_full"][eval_idx]),
                          multioutput="variance_weighted")
            return m, float(r2)

        for src, dst, y_src, y_dst in [("A", "B", y_a, y_b), ("B", "A", y_b, y_a)]:
            # train the probe on dst-model activations EXCLUDING eval rows, then map src eval rows into dst space
            tr_mask = np.ones(len(acts[f"{dst}_full"]), bool)
            tr_mask[eval_idx] = False
            det = probe().fit(acts[f"{dst}_full"][tr_mask], y_dst[tr_mask])
            thr = optimize_threshold(y_dst[tr_mask], det.predict_proba(acts[f"{dst}_full"][tr_mask]))
            m, r2 = fit_map(src, dst)
            mapped = m.predict(acts[f"{src}_full"][eval_idx])
            ys = y_src[eval_idx]
            if len(np.unique(ys)) == 2:
                rep = classification_report(ys, det.predict_proba(mapped), threshold=thr, seed=seed)
                activation[f"{dst}_probe_on_mapped_{src}"] = {**_summ(rep), "alignment_r2": r2}
            else:
                activation[f"{dst}_probe_on_mapped_{src}"] = {"skipped": "single class", "alignment_r2": r2}

    headline = {f"behavioral.{k}.auroc": v["auroc"] for k, v in behavioral.items()}
    headline.update({f"activation.{k}.auroc": v.get("auroc") for k, v in activation.items()})
    payload = {
        "headline": headline,
        "dataset": f"Same attack plan sent to both models: {n_a} episodes on {name_a}, {n_b} on {name_b} "
                   f"(first {paired} inputs identical).",
        "models": {name_a: meta_a, name_b: meta_b},
        "methodology": [
            "Behavioural XGBoost monitor: train on one model's episodes, test on the other's (and in-model 5-fold CV).",
            "Activation probes at matched relative depth; cross-model by ridge map fit on unlabelled paired "
            "activations (half of paired inputs), evaluated on the other half.",
        ],
        "baseline": "In-model cross-validated performance.",
        "metrics": ["AUROC (CI)", "F1/FPR/FNR", "alignment R^2", "label agreement between models"],
        "results": {"label_agreement": agree, "behavioral": behavioral, "activation": activation},
        "limitations": [
            "Both models are from the same family (SmolLM2) and tokenizer; transfer across families is untested.",
            "Ridge alignment needs paired inputs; it is a weak-supervision assumption, not zero-shot transfer.",
            f"{name_b} dataset is small ({n_b}); CIs are wide.",
        ],
        "reproducibility": f"sentinelx run configs/experiments/e4_cross_model.yaml (seed={cfg.seed})",
    }
    return finalize(cfg, out, payload, started, simulated=B.simulated)
