"""Multi-view ensembles: combine detectors that may each read a different feature view
(e.g. behavioural text features + residual-stream activations)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from sentinelx.monitoring.classifiers import Detector

Views = dict[str, np.ndarray]
Member = tuple[str, Callable[[], Detector]]  # (view name, detector factory)


class MultiViewEnsemble:
    def __init__(self, members: list[Member], method: Literal["mean", "stack", "max"] = "stack",
                 folds: int = 5, seed: int = 0) -> None:
        if not members:
            raise ValueError("ensemble needs at least one member")
        self.members = members
        self.method = method
        self.folds = folds
        self.seed = seed
        self.name = f"ensemble-{method}"
        self.fitted: list[Detector] = []
        self.meta: LogisticRegression | None = None

    def _member_probs(self, views: Views) -> np.ndarray:
        return np.column_stack([d.predict_proba(views[v]) for (v, _), d in zip(self.members, self.fitted, strict=True)])

    def fit(self, views: Views, y: np.ndarray) -> MultiViewEnsemble:
        y = np.asarray(y).astype(int)
        self.fitted = [factory().fit(views[v], y) for v, factory in self.members]
        if self.method == "stack":
            folds = max(2, min(self.folds, int(np.bincount(y).min())))
            oof = np.zeros((len(y), len(self.members)))
            skf = StratifiedKFold(folds, shuffle=True, random_state=self.seed)
            for tr, te in skf.split(np.zeros(len(y)), y):
                for j, (v, factory) in enumerate(self.members):
                    oof[te, j] = factory().fit(views[v][tr], y[tr]).predict_proba(views[v][te])
            self.meta = LogisticRegression(max_iter=1000).fit(oof, y)
        return self

    def predict_proba(self, views: Views) -> np.ndarray:
        P = self._member_probs(views)
        if self.method == "mean":
            return P.mean(1)
        if self.method == "max":
            return P.max(1)
        assert self.meta is not None
        return np.asarray(self.meta.predict_proba(P)[:, 1])

    def member_weights(self) -> list[float]:
        return self.meta.coef_[0].tolist() if self.meta is not None else []
