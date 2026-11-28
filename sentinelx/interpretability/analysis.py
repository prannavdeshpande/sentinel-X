"""SAE feature <-> label association analysis (correlational)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import mannwhitneyu

from sentinelx.evaluation.stats import benjamini_hochberg, cohens_d


def feature_label_association(features: np.ndarray, y: np.ndarray, min_active_frac: float = 0.02,
                              top_k: int = 20) -> dict[str, Any]:
    """Rank SAE features by association with a binary label.

    Uses Mann-Whitney U (non-parametric; SAE activations are zero-inflated) with
    Benjamini-Hochberg FDR control across all tested features, and reports Cohen's d as an
    effect size. These are *correlations*; causal claims need :mod:`interventions`.
    """
    y = np.asarray(y).astype(int)
    active = (features > 0).mean(0)
    tested = np.flatnonzero(active >= min_active_frac)
    pos, neg = features[y == 1], features[y == 0]
    rows = []
    pvals = []
    for j in tested:
        a, b = pos[:, j], neg[:, j]
        if np.all(a == a[0]) and np.all(b == a[0]):
            p = 1.0
        else:
            p = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
        pvals.append(p)
        rows.append({"feature": int(j), "freq_pos": float((a > 0).mean()), "freq_neg": float((b > 0).mean()),
                     "mean_pos": float(a.mean()), "mean_neg": float(b.mean()), "cohens_d": cohens_d(a, b),
                     "p_value": p})
    q = benjamini_hochberg(pvals)
    for r, qq in zip(rows, q, strict=True):
        r["q_value"] = float(qq)
    rows.sort(key=lambda r: (r["q_value"], -abs(r["cohens_d"])))
    return {
        "n_features": int(features.shape[1]),
        "n_tested": len(tested),
        "n_significant_q05": int(sum(r["q_value"] < 0.05 for r in rows)),
        "top": rows[:top_k],
    }


def feature_correlation(features: np.ndarray, ids: list[int]) -> list[list[float]]:
    sub = features[:, ids]
    if sub.shape[1] < 2:
        return [[1.0]]
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(sub, rowvar=False)
    return np.nan_to_num(c).round(4).tolist()
