"""Pattern-level model priors and GNN similarity confidence from notebook 06."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def fit_series_warmup(df_train: pd.DataFrame, X_train: np.ndarray, y_train: np.ndarray,
                      lambda_reg: float = 1e-2):
    """Fit per-series ridge OLS initial coefficients and inverse covariance."""
    warm_theta, warm_P = {}, {}
    series_ids = df_train["series_id"].to_numpy()
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    for sid in df_train["series_id"].unique():
        mask = series_ids == sid
        X_series, y_series = X[mask], y[mask]
        if len(y_series) == 0:
            continue
        X_bias = np.column_stack([X_series, np.ones(len(X_series))])
        regularized = X_bias.T @ X_bias + lambda_reg * np.eye(X_bias.shape[1])
        inverse = np.linalg.pinv(regularized)
        warm_theta[sid] = (inverse @ X_bias.T @ y_series).reshape(-1, 1)
        warm_P[sid] = inverse
    return warm_theta, warm_P


def build_pattern_priors(
    df_train: pd.DataFrame,
    warm_theta: Mapping[str, np.ndarray],
    q_config: dict,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Average warm-start coefficients by pattern and normalize saved confidence keys."""
    series_pattern = df_train.groupby("series_id")["pattern_type"].first()
    pattern_theta = {
        pattern: np.mean([warm_theta[sid] for sid in members if sid in warm_theta], axis=0)
        for pattern, members in series_pattern.groupby(series_pattern).groups.items()
        if any(sid in warm_theta for sid in members)
    }
    theta_by_series = {sid: pattern_theta[pattern] for sid, pattern in series_pattern.items() if pattern in pattern_theta}
    raw = q_config.get("pattern_conf", {})
    confidence = {str(key): float(value) for key, value in raw.items()}
    return theta_by_series, confidence


def gnn_pattern_confidence(embeddings: np.ndarray, series_ids: list[str], pattern_types: list[str], top_k: int = 3) -> dict[str, float]:
    """Score each series by mean cosine similarity to its top same-pattern neighbors."""
    vectors = np.asarray(embeddings, dtype=float)
    if len(vectors) != len(series_ids) or len(series_ids) != len(pattern_types):
        raise ValueError("Embeddings, series_ids and pattern_types must align")
    similarity = cosine_similarity(vectors)
    np.fill_diagonal(similarity, -np.inf)
    confidence = {}
    for i, sid in enumerate(series_ids):
        neighbors = [j for j, pattern in enumerate(pattern_types) if pattern == pattern_types[i] and j != i]
        best = np.sort(similarity[i, neighbors])[-top_k:] if neighbors else np.asarray([])
        confidence[str(sid)] = float(np.mean(best)) if len(best) else 0.5
    return confidence


class PatternMemory:
    """Small reusable holder for series-specific priors and GNN confidence."""

    def __init__(self, theta_by_series: Mapping[str, np.ndarray], confidence: Mapping[str, float]):
        self.theta_by_series = dict(theta_by_series)
        self.confidence = {str(key): float(value) for key, value in confidence.items()}

    def prior_for(self, series_id: str) -> np.ndarray:
        return self.theta_by_series[series_id]

    def confidence_for(self, series_id: str) -> float:
        return self.confidence.get(str(series_id), 0.5)
