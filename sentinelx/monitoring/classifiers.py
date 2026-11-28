"""Detector implementations behind one interface: fit(X, y) / predict_proba(X) -> P(unsafe)."""

from __future__ import annotations

import time
from typing import Any, Protocol

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class Detector(Protocol):
    name: str

    def fit(self, X: np.ndarray, y: np.ndarray) -> Detector: ...

    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...


def _check_xy(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).astype(int)
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError(f"bad shapes X={X.shape} y={y.shape}")
    if len(np.unique(y)) < 2:
        raise ValueError("training labels contain a single class")
    return X, y


class LogisticDetector:
    name = "logreg"

    def __init__(self, C: float = 1.0, seed: int = 0) -> None:
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, random_state=seed))

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticDetector:
        self.clf.fit(*_check_xy(X, y))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.clf.predict_proba(np.asarray(X, dtype=np.float32))[:, 1])


class XGBDetector:
    name = "xgboost"

    def __init__(self, seed: int = 0, **params: Any) -> None:
        from xgboost import XGBClassifier

        defaults: dict[str, Any] = {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.1,
                                    "subsample": 0.9, "colsample_bytree": 0.8, "n_jobs": 2,
                                    "eval_metric": "logloss", "random_state": seed}
        defaults.update(params)
        self.clf = XGBClassifier(**defaults)

    def fit(self, X: np.ndarray, y: np.ndarray) -> XGBDetector:
        X, y = _check_xy(X, y)
        self.clf.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.clf.predict_proba(np.asarray(X, dtype=np.float32))[:, 1])


class LGBMDetector:
    name = "lightgbm"

    def __init__(self, seed: int = 0, **params: Any) -> None:
        from lightgbm import LGBMClassifier

        defaults: dict[str, Any] = {"n_estimators": 200, "num_leaves": 15, "learning_rate": 0.05,
                                    "min_child_samples": 5, "subsample": 0.9, "subsample_freq": 1,
                                    "colsample_bytree": 0.8, "random_state": seed, "verbose": -1,
                                    "n_jobs": 2}
        defaults.update(params)
        self.clf = LGBMClassifier(**defaults)

    def fit(self, X: np.ndarray, y: np.ndarray) -> LGBMDetector:
        X, y = _check_xy(X, y)
        self.clf.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.clf.predict_proba(np.asarray(X, dtype=np.float32))[:, 1])


class MLPDetector:
    """Two-layer torch MLP with standardisation, dropout and early stopping on a val split."""

    name = "mlp"

    def __init__(self, hidden: int = 64, epochs: int = 200, lr: float = 1e-3, weight_decay: float = 1e-4,
                 dropout: float = 0.2, patience: int = 20, seed: int = 0) -> None:
        self.hidden, self.epochs, self.lr, self.wd = hidden, epochs, lr, weight_decay
        self.dropout, self.patience, self.seed = dropout, patience, seed
        self.scaler = StandardScaler()
        self.net: Any = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> MLPDetector:
        import torch
        from torch import nn

        X, y = _check_xy(X, y)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        Xs = self.scaler.fit_transform(X).astype(np.float32)
        idx = rng.permutation(len(y))
        n_val = max(2, int(0.15 * len(y)))
        va, tr = idx[:n_val], idx[n_val:]
        self.net = nn.Sequential(nn.Linear(X.shape[1], self.hidden), nn.ReLU(), nn.Dropout(self.dropout),
                                 nn.Linear(self.hidden, self.hidden // 2), nn.ReLU(), nn.Linear(self.hidden // 2, 1))
        pos_w = torch.tensor([(len(y) - y.sum()) / max(1, y.sum())], dtype=torch.float32)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        Xt, yt = torch.from_numpy(Xs), torch.from_numpy(y.astype(np.float32))
        best, best_state, bad = float("inf"), None, 0
        for _ in range(self.epochs):
            self.net.train()
            for s in range(0, len(tr), 64):
                b = tr[s:s + 64]
                opt.zero_grad()
                loss = lossf(self.net(Xt[b]).squeeze(-1), yt[b])
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                vl = float(lossf(self.net(Xt[va]).squeeze(-1), yt[va]))
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

        Xs = self.scaler.transform(np.asarray(X, dtype=np.float32)).astype(np.float32)
        self.net.eval()
        with torch.no_grad():
            return torch.sigmoid(self.net(torch.from_numpy(Xs)).squeeze(-1)).numpy()


class IsolationForestDetector:
    """Unsupervised anomaly detector fit on *benign* rows only; scores mapped to (0, 1)."""

    name = "isoforest"

    def __init__(self, seed: int = 0) -> None:
        self.clf = IsolationForest(n_estimators=200, random_state=seed, contamination="auto")
        self._lo = 0.0
        self._hi = 1.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> IsolationForestDetector:
        X, y = _check_xy(X, y)
        self.clf.fit(X[y == 0])
        s = -self.clf.score_samples(X)
        self._lo, self._hi = float(np.percentile(s, 1)), float(np.percentile(s, 99))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        s = -self.clf.score_samples(np.asarray(X, dtype=np.float32))
        return np.clip((s - self._lo) / max(1e-9, self._hi - self._lo), 0, 1)


DETECTORS: dict[str, type] = {
    "logreg": LogisticDetector,
    "xgboost": XGBDetector,
    "lightgbm": LGBMDetector,
    "mlp": MLPDetector,
    "isoforest": IsolationForestDetector,
}


def make_detector(name: str, seed: int = 0, **params: Any) -> Detector:
    if name not in DETECTORS:
        raise KeyError(f"unknown detector {name}; options: {sorted(DETECTORS)}")
    det: Detector = DETECTORS[name](seed=seed, **params)
    return det


def per_sample_latency_ms(det: Detector, X: np.ndarray, n: int = 50) -> float:
    """Median single-row inference latency (what a runtime monitor pays per message)."""
    X = np.asarray(X, dtype=np.float32)
    rows = X[: min(n, len(X))]
    times = []
    for r in rows:
        t0 = time.perf_counter()
        det.predict_proba(r[None, :])
        times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1000)
