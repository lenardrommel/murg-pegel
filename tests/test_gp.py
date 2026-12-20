"""python -m pytest tests  (or: python tests/test_gp.py)"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pegel.gp import GP  # noqa: E402


def test_nlml_gradient_matches_finite_differences():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 3))
    y = np.sin(X[:, 0]) + 0.1 * rng.normal(size=40)
    theta = np.array([0.2, -0.3, 0.5, math.log(0.8), math.log(0.15)])
    _, g = GP.nlml(theta, X, y)
    eps = 1e-5
    for i in range(len(theta)):
        e = np.zeros_like(theta)
        e[i] = eps
        fd = (GP.nlml(theta + e, X, y)[0] - GP.nlml(theta - e, X, y)[0]) / (2 * eps)
        assert abs(fd - g[i]) < 1e-4 * max(1, abs(fd)), (i, fd, g[i])


def test_learns_signal_and_ignores_irrelevant_inputs():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 4))
    y = 0.4 * np.tanh(2 * X[:, 1]) + 0.05 * rng.normal(size=300)
    gp = GP.fit(X, y)
    Xs = rng.normal(size=(200, 4))
    mu, var = gp.predict(Xs)
    rmse = float(np.sqrt(((mu - 0.4 * np.tanh(2 * Xs[:, 1])) ** 2).mean()))
    assert rmse < 0.06, rmse
    ls = np.exp(gp.theta[:4])
    assert ls[1] < min(ls[0], ls[2], ls[3]), ls  # ARD finds the relevant input


def test_reverts_to_zero_far_from_data():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(100, 2))
    y = 0.3 + 0.05 * rng.normal(size=100)
    gp = GP.fit(X, y)
    mu, var = gp.predict(np.array([[40.0, 40.0]]))
    assert abs(mu[0]) < 1e-3 and var[0] > 0.5 * math.exp(2 * gp.theta[-2])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
