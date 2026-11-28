"""Decision-threshold selection (always on validation data, never on the test split)."""

from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.metrics import f1_score, roc_curve


def optimize_threshold(y: np.ndarray, p: np.ndarray,
                       method: Literal["youden", "f1", "fpr"] = "youden",
                       target_fpr: float = 0.05) -> float:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    if len(np.unique(y)) < 2:
        return 0.5
    if method == "f1":
        cands = np.unique(np.quantile(p, np.linspace(0, 1, 101)))
        scores = [f1_score(y, p >= t, zero_division=0) for t in cands]
        return float(cands[int(np.argmax(scores))])
    fpr, tpr, thr = roc_curve(y, p)
    thr = np.clip(thr, 0, 1)
    if method == "fpr":
        ok = np.flatnonzero(fpr <= target_fpr)
        return float(thr[ok[-1]]) if ok.size else 1.0
    return float(thr[int(np.argmax(tpr - fpr))])
