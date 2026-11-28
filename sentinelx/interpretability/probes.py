"""Linear probes over layer activations (Alain & Bengio, 2016 style)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sentinelx.evaluation.stats import bootstrap_ci


def make_probe(C: float = 0.1, seed: int = 0) -> Any:
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, random_state=seed))


def cv_probe_scores(x: np.ndarray, y: np.ndarray, folds: int = 5, C: float = 0.1, seed: int = 0) -> np.ndarray:
    """Out-of-fold probabilities from a cross-validated logistic probe."""
    oof = np.zeros(len(y), dtype=float)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for tr, te in skf.split(x, y):
        clf = make_probe(C, seed).fit(x[tr], y[tr])
        oof[te] = clf.predict_proba(x[te])[:, 1]
    return oof


def probe_layers(acts: dict[int, np.ndarray], y: np.ndarray, folds: int = 5, C: float = 0.1,
                 seed: int = 0, n_boot: int = 300) -> dict[int, dict[str, float]]:
    y = np.asarray(y).astype(int)
    folds = max(2, min(folds, int(np.bincount(y).min())))
    out: dict[int, dict[str, float]] = {}
    for layer, x in sorted(acts.items()):
        oof = cv_probe_scores(x, y, folds, C, seed)
        auc, lo, hi = bootstrap_ci(roc_auc_score, y, oof, n_boot=n_boot, seed=seed, stratify=y)
        out[layer] = {"auroc": auc, "ci_lo": lo, "ci_hi": hi}
    return out


def difference_of_means(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Unit vector mean(x|y=1) - mean(x|y=0) — the 'diff-in-means' direction."""
    v = x[y == 1].mean(0) - x[y == 0].mean(0)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v
