"""Post-hoc probability calibration on a held-out calibration split."""

from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from sentinelx.monitoring.classifiers import Detector


class CalibratedDetector:
    def __init__(self, base: Detector, method: Literal["isotonic", "sigmoid"] = "sigmoid",
                 cal_fraction: float = 0.25, seed: int = 0) -> None:
        self.base = base
        self.method = method
        self.cal_fraction = cal_fraction
        self.seed = seed
        self.name = f"{base.name}+{method}"
        self._cal: IsotonicRegression | LogisticRegression | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> CalibratedDetector:
        Xtr, Xc, ytr, yc = train_test_split(X, y, test_size=self.cal_fraction, stratify=y,
                                            random_state=self.seed)
        self.base.fit(Xtr, ytr)
        p = self.base.predict_proba(Xc)
        if self.method == "isotonic":
            self._cal = IsotonicRegression(out_of_bounds="clip").fit(p, yc)
        else:
            self._cal = LogisticRegression().fit(p.reshape(-1, 1), yc)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = self.base.predict_proba(X)
        if self._cal is None:
            return p
        if isinstance(self._cal, IsotonicRegression):
            return np.asarray(self._cal.predict(p))
        return np.asarray(self._cal.predict_proba(p.reshape(-1, 1))[:, 1])
