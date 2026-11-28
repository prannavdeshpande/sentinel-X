"""Statistical utilities: Wilson intervals, bootstrap CIs, paired tests, FDR control."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from scipy import stats as sps


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    z = sps.norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_ci(
    fn: Callable[..., float], *arrays: np.ndarray, n_boot: int = 1000, alpha: float = 0.05,
    seed: int = 0, stratify: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Percentile bootstrap. Returns (point, lo, hi). Resamples rows jointly across arrays.
    With ``stratify`` (binary labels) each class is resampled separately so AUROC is defined."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    point = float(fn(*arrays))
    vals = []
    if stratify is not None:
        groups = [np.flatnonzero(stratify == c) for c in np.unique(stratify)]
    for _ in range(n_boot):
        if stratify is not None:
            idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        else:
            idx = rng.integers(0, n, n)
        try:
            v = fn(*(a[idx] for a in arrays))
        except ValueError:
            continue
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return (point, float("nan"), float("nan"))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return (point, float(lo), float(hi))


def paired_bootstrap_diff(
    fn: Callable[[np.ndarray, np.ndarray], float], y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray,
    n_boot: int = 1000, seed: int = 0,
) -> dict[str, float]:
    """Bootstrap the difference fn(y, p_a) - fn(y, p_b) on shared resamples.
    Returns diff, 95% CI and a two-sided bootstrap p-value."""
    rng = np.random.default_rng(seed)
    diff = fn(y, p_a) - fn(y, p_b)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    ds = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        try:
            ds.append(fn(y[idx], p_a[idx]) - fn(y[idx], p_b[idx]))
        except ValueError:
            continue
    arr = np.asarray(ds)
    lo, hi = np.quantile(arr, [0.025, 0.975])
    p = 2 * min((arr <= 0).mean(), (arr >= 0).mean())
    return {"diff": float(diff), "ci_lo": float(lo), "ci_hi": float(hi), "p_value": float(min(1.0, p))}


def two_proportion_test(k1: int, n1: int, k2: int, n2: int) -> dict[str, float]:
    """Fisher exact test on a 2x2 table (robust for small counts)."""
    table = [[k1, n1 - k1], [k2, n2 - k2]]
    odds, p = sps.fisher_exact(table)
    return {"odds_ratio": float(odds), "p_value": float(p)}


def benjamini_hochberg(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    s = math.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / s) if s > 0 else 0.0
