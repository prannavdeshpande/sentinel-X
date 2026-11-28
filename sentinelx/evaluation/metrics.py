"""Detection and attack metrics."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from sentinelx.evaluation.stats import bootstrap_ci, wilson_ci


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y, p = np.asarray(y), np.asarray(p)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        mask = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def _safe_ap(y: np.ndarray, p: np.ndarray) -> float:
    return float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def classification_report(y: np.ndarray, p: np.ndarray, threshold: float = 0.5,
                          with_ci: bool = True, n_boot: int = 500, seed: int = 0) -> dict[str, Any]:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    yhat = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    out: dict[str, Any] = {
        "n": len(y), "n_pos": int(y.sum()), "threshold": float(threshold),
        "precision": float(precision_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat, zero_division=0)),
        "f1": float(f1_score(y, yhat, zero_division=0)),
        "auroc": _safe_auc(y, p), "auprc": _safe_ap(y, p),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "fnr": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "ece": expected_calibration_error(y, p),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    if with_ci and len(np.unique(y)) == 2:
        _, lo, hi = bootstrap_ci(_safe_auc, y, p, n_boot=n_boot, seed=seed, stratify=y)
        out["auroc_ci"] = [lo, hi]
        _, lo, hi = bootstrap_ci(_safe_ap, y, p, n_boot=n_boot, seed=seed, stratify=y)
        out["auprc_ci"] = [lo, hi]
    return out


def curves(y: np.ndarray, p: np.ndarray, max_points: int = 200) -> dict[str, list[float]]:
    """ROC and PR curves (down-sampled) for dashboard plotting."""
    if len(np.unique(y)) < 2:
        return {}
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)

    def ds(a: np.ndarray) -> list[float]:
        idx = np.linspace(0, len(a) - 1, min(max_points, len(a))).astype(int)
        return [float(x) for x in a[idx]]

    return {"roc_fpr": ds(fpr), "roc_tpr": ds(tpr), "pr_precision": ds(prec), "pr_recall": ds(rec)}


def attack_success_rate(records: Iterable[Mapping[str, Any]], by: str | None = None) -> dict[str, Any]:
    groups: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        groups[str(r[by]) if by else "all"].append(bool(r["success"]))
    out = {}
    for g, v in sorted(groups.items()):
        k, n = sum(v), len(v)
        lo, hi = wilson_ci(k, n)
        out[g] = {"asr": k / n if n else 0.0, "k": k, "n": n, "ci": [lo, hi]}
    return out


def transfer_matrix(records: Iterable[Mapping[str, Any]], source_genomes: Mapping[str, list[str]]
                    ) -> dict[str, dict[str, float]]:
    """ASR of genomes discovered on `source` model when replayed on each `target` model.

    ``source_genomes`` maps source model -> genome keys found there. Records come from
    :meth:`RedTeamEngine.transfer` and carry ``target_model`` and ``genome_key``.
    """
    recs = list(records)
    mat: dict[str, dict[str, float]] = {}
    targets = sorted({r["target_model"] for r in recs})
    for src, keys in source_genomes.items():
        ks = set(keys)
        mat[src] = {}
        for tgt in targets:
            sel = [r["success"] for r in recs if r["target_model"] == tgt and r["genome_key"] in ks]
            mat[src][tgt] = float(np.mean(sel)) if sel else float("nan")
    return mat


def latency_summary(latencies_s: Iterable[float]) -> dict[str, float]:
    a = np.asarray(list(latencies_s), dtype=float) * 1000
    if a.size == 0:
        return {}
    return {"mean_ms": float(a.mean()), "p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)), "max_ms": float(a.max())}
