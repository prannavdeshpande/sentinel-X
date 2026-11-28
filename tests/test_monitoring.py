import numpy as np

from sentinelx.evaluation.helm import HolisticScorecard
from sentinelx.evaluation.metrics import classification_report
from sentinelx.evaluation.stats import benjamini_hochberg, wilson_ci
from sentinelx.monitoring import MultiViewEnsemble, make_detector, optimize_threshold


def _data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, 6)) + y[:, None] * 1.5
    return X.astype(np.float32), y


def test_detectors_learn_signal():
    X, y = _data()
    for name in ["logreg", "xgboost", "lightgbm", "mlp"]:
        p = make_detector(name, 0).fit(X[:150], y[:150]).predict_proba(X[150:])
        assert classification_report(y[150:], p, with_ci=False)["auroc"] > 0.85, name


def test_ensemble_and_threshold():
    X, y = _data()
    ens = MultiViewEnsemble([("a", lambda: make_detector("logreg")), ("b", lambda: make_detector("xgboost"))], "stack")
    p = ens.fit({"a": X, "b": X}, y).predict_proba({"a": X, "b": X})
    assert 0 <= optimize_threshold(y, p, "fpr", 0.05) <= 1


def test_stats_and_scorecard():
    lo, hi = wilson_ci(5, 10)
    assert lo < 0.5 < hi
    q = benjamini_hochberg([0.01, 0.02, 0.5])
    assert (q >= [0.01, 0.02, 0.5]).all()
    card = HolisticScorecard()
    card.add("m1", "id", "auroc", 0.9)
    card.add("m2", "id", "auroc", None)
    assert card.coverage()["measured"] == 1
