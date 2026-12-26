"""Hand-written ridge regression (weighted normal equations + own solver).

This environment's numpy/BLAS build crashes on `@`/`np.linalg.solve`, so the
normal equations are assembled with `np.einsum` and solved with a small
hand-written Gaussian-elimination routine.  Everything is still numpy-only and
from scratch; no linear-algebra package call is needed.
"""
from __future__ import annotations

import numpy as np


def solve_linear_system(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve A x = b by Gaussian elimination with partial pivoting.

    A is expected to be small (number of features), symmetric positive
    definite after ridge regularisation.  No numpy.linalg call is used.
    """
    A = np.asarray(A, dtype=float).copy()
    b = np.asarray(b, dtype=float).copy()
    n = len(b)
    M = np.hstack([A, b.reshape(-1, 1)])
    for k in range(n):
        piv = k + int(np.argmax(np.abs(M[k:, k])))
        if abs(M[piv, k]) < 1e-12:
            # tiny jitter for numerical safety
            M[k, k] += 1e-8
            piv = k
        if piv != k:
            tmp = M[k].copy()
            M[k] = M[piv]
            M[piv] = tmp
        pivot = M[k, k]
        if abs(pivot) < 1e-15:
            continue
        for i in range(k + 1, n):
            factor = M[i, k] / pivot
            if factor != 0.0:
                M[i, k:] -= factor * M[k, k:]
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        s = M[i, n] - float((M[i, i + 1 : n] * x[i + 1 : n]).sum())
        x[i] = s / M[i, i] if abs(M[i, i]) > 1e-15 else 0.0
    return x


class RidgeRegressor:
    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "RidgeRegressor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        w = w / np.mean(w)
        x_mean = np.sum(X * w[:, None], axis=0) / np.sum(w)
        y_mean = float(np.sum(y * w) / np.sum(w))
        Xc = X - x_mean
        yc = y - y_mean
        Xw = Xc * w[:, None]
        # Gram matrix without BLAS matmul.
        A = np.einsum("ni,nj->ij", Xw, Xc, optimize=False) + self.alpha * np.eye(d)
        b = (Xw * yc[:, None]).sum(axis=0)
        coef = solve_linear_system(A, b)
        self.coef_ = coef
        self.intercept_ = float(y_mean - (x_mean * coef).sum())
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("RidgeRegressor is not fitted")
        X = np.asarray(X, dtype=float)
        return (X * self.coef_[None, :]).sum(axis=1) + self.intercept_
