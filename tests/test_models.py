import numpy as np

from fairaudit.models import LogReg, Scorecard, make_model


def test_logreg_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20000, 2))
    p = 1 / (1 + np.exp(-(0.5 + 1.5 * X[:, 0] - 1.0 * X[:, 1])))
    y = (rng.random(20000) < p).astype(int)
    m = LogReg(l2=1e-6).fit(X, y)
    w = m.w[1:] / m.sd
    assert abs(w[0] - 1.5) < 0.1 and abs(w[1] + 1.0) < 0.1


def test_scorecard_probabilities_are_valid_and_informative():
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.normal(size=5000), rng.integers(0, 2, 5000)])
    y = (rng.random(5000) < 1 / (1 + np.exp(-2 * X[:, 0]))).astype(int)
    p = Scorecard().fit(X, y).predict_proba(X)
    assert p.min() > 0 and p.max() < 1
    assert p[X[:, 0] > 1].mean() > p[X[:, 0] < -1].mean() + 0.4


def test_make_model_rejects_unknown():
    import pytest
    with pytest.raises(ValueError):
        make_model("forest")
