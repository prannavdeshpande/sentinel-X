"""Cross-validated evaluation helpers shared by monitoring experiments."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold

from sentinelx.evaluation.metrics import classification_report
from sentinelx.monitoring.classifiers import Detector
from sentinelx.monitoring.thresholds import optimize_threshold

Factory = Callable[[], Detector]


def oof_predictions(factory: Factory, X: np.ndarray, y: np.ndarray, folds: int = 5, seed: int = 0
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold probabilities and per-fold validation-chosen thresholds (Youden on the
    training fold, applied to the held-out fold)."""
    y = np.asarray(y).astype(int)
    folds = max(2, min(folds, int(np.bincount(y).min())))
    oof = np.zeros(len(y))
    thr = np.zeros(len(y))
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y):
        det = factory().fit(X[tr], y[tr])
        oof[te] = det.predict_proba(X[te])
        thr[te] = optimize_threshold(y[tr], det.predict_proba(X[tr]), "youden")
    return oof, thr


def evaluate_oof(factory: Factory, X: np.ndarray, y: np.ndarray, folds: int = 5, seed: int = 0
                 ) -> tuple[dict[str, Any], np.ndarray]:
    oof, thr = oof_predictions(factory, X, y, folds, seed)
    rep = classification_report(y, oof, threshold=float(np.median(thr)), seed=seed)
    return rep, oof


def train_test_eval(factory: Factory, Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, yte: np.ndarray,
                    seed: int = 0) -> tuple[dict[str, Any], np.ndarray, Detector]:
    det = factory().fit(Xtr, ytr)
    t = optimize_threshold(ytr, det.predict_proba(Xtr), "youden")
    p = det.predict_proba(Xte)
    return classification_report(yte, p, threshold=t, seed=seed), p, det


def time_fn(fn: Callable[[], Any], repeats: int = 20) -> float:
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts) * 1000)
