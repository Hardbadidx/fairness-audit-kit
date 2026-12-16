"""Two small credit models written in numpy so results are identical everywhere.

* ``LogReg``: L2-regularised logistic regression fitted with Newton's method.
* ``Scorecard``: each numeric feature cut into quantile bins, one-hot encoded,
  then the same logistic regression: the classic bank "scorecard" shape.
"""
from __future__ import annotations

import numpy as np


class LogReg:
    def __init__(self, l2: float = 1e-2, iters: int = 30):
        self.l2, self.iters = l2, iters

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.mu = X.mean(0)
        self.sd = X.std(0)
        self.sd[self.sd == 0] = 1.0
        Z = np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd])
        w = np.zeros(Z.shape[1])
        reg = np.full(Z.shape[1], self.l2)
        reg[0] = 0.0
        for _ in range(self.iters):
            p = 1 / (1 + np.exp(-Z @ w))
            grad = Z.T @ (p - y) + reg * w
            H = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(reg) + 1e-9 * np.eye(len(w))
            step = np.linalg.solve(H, grad)
            w -= step
            if np.max(np.abs(step)) < 1e-10:
                break
        self.w = w
        return self

    def predict_proba(self, X):
        Z = np.column_stack([np.ones(len(X)), (np.asarray(X, float) - self.mu) / self.sd])
        return 1 / (1 + np.exp(-Z @ self.w))


class Scorecard:
    def __init__(self, bins: int = 5, l2: float = 1.0):
        self.bins, self.l2 = bins, l2

    def _encode(self, X):
        out = []
        for j, edges in enumerate(self.edges):
            if edges is None:  # binary column, keep as is
                out.append(X[:, j:j + 1])
                continue
            idx = np.searchsorted(edges, X[:, j], side="right")
            out.append(np.eye(len(edges) + 1)[idx][:, 1:])
        return np.column_stack(out)

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.edges = []
        for j in range(X.shape[1]):
            u = np.unique(X[:, j])
            if len(u) <= 2:
                self.edges.append(None)
            else:
                q = np.unique(np.quantile(X[:, j], np.linspace(0, 1, self.bins + 1)[1:-1]))
                self.edges.append(q)
        self.lr = LogReg(l2=self.l2).fit(self._encode(X), y)
        return self

    def predict_proba(self, X):
        return self.lr.predict_proba(self._encode(np.asarray(X, float)))


def make_model(kind: str):
    if kind == "logreg":
        return LogReg()
    if kind == "scorecard":
        return Scorecard()
    raise ValueError(f"unknown model kind {kind!r}")
