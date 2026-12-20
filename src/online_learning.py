"""Online linear and recursive least-squares learners from notebook 03."""

from __future__ import annotations

import numpy as np


class OnlineLinearRegression:
    """Simple SGD linear regressor with a scalar bias."""

    def __init__(self, n_features: int, lr: float = 0.005, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, 1e-3, size=n_features)
        self.b = 0.0
        self.lr = lr

    def predict(self, x) -> float:
        return float(np.asarray(x, float) @ self.w + self.b)

    def update(self, x, y, lr: float | None = None) -> None:
        rate = self.lr if lr is None else lr
        vector = np.asarray(x, float)
        error = float(y) - self.predict(vector)
        self.w += rate * error * vector
        self.b += rate * error


class RLS:
    """Recursive least squares; callers append a bias feature when required."""

    def __init__(self, n_features: int, lam: float = 0.995, delta: float = 1.0,
                 theta_init=None, P_init=None):
        self.theta = np.zeros(n_features) if theta_init is None else np.asarray(theta_init, float).copy()
        self.P = np.eye(n_features) / delta if P_init is None else np.asarray(P_init, float).copy()
        self.lam = lam

    def predict(self, x) -> float:
        return float(np.asarray(x, float) @ self.theta)

    def update(self, x, y) -> None:
        vector = np.asarray(x, float).reshape(-1, 1)
        error = float(y) - float((vector.T @ self.theta.reshape(-1, 1)).item())
        px = self.P @ vector
        gain = px / (self.lam + float((vector.T @ px).item()))
        self.theta = self.theta + gain.ravel() * error
        self.P = (self.P - gain @ vector.T @ self.P) / self.lam


def prequential_eval(model, X, y) -> np.ndarray:
    """Predict before updating on each next observation (test-then-train)."""
    features = np.asarray(X)
    target = np.asarray(y, dtype=float).reshape(-1)
    if len(features) != len(target):
        raise ValueError("X and y must have the same number of rows")
    predictions = np.empty(len(target), dtype=float)
    for i, (x_i, y_i) in enumerate(zip(features, target)):
        predictions[i] = model.predict(x_i)
        model.update(x_i, y_i)
    return predictions
