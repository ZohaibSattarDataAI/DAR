"""Hybrid cosine and temporal-correlation graph construction from notebook 04."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def build_series_graph(
    df_train: pd.DataFrame,
    X_train: np.ndarray,
    k_neighbors: int = 8,
) -> dict:
    """Build mean-feature nodes, pattern labels and a symmetric hybrid kNN graph."""
    if k_neighbors < 1:
        raise ValueError("k_neighbors must be positive")
    series_ids = sorted(df_train["series_id"].unique())
    series_index = {sid: i for i, sid in enumerate(series_ids)}
    values = np.asarray(X_train, dtype=np.float32)
    if len(values) != len(df_train):
        raise ValueError("X_train rows must align with df_train")
    node_x = np.zeros((len(series_ids), values.shape[1]), dtype=np.float32)
    for sid, index in series_index.items():
        node_x[index] = values[df_train["series_id"].to_numpy() == sid].mean(axis=0)

    series_pattern = df_train.groupby("series_id")["pattern_type"].first()
    pattern_names = sorted(series_pattern.unique())
    pattern_index = {pattern: i for i, pattern in enumerate(pattern_names)}
    node_y = np.array([pattern_index[series_pattern[sid]] for sid in series_ids], dtype=np.int64)

    feature_similarity = cosine_similarity(node_x)
    sales_by_date = df_train.pivot_table(index="date", columns="series_id", values="sales_units").reindex(columns=series_ids)
    correlation_similarity = sales_by_date.corr().fillna(0).to_numpy()
    similarity = 0.5 * feature_similarity + 0.5 * correlation_similarity
    np.fill_diagonal(similarity, -np.inf)
    edges: list[tuple[int, int]] = []
    for i in range(len(series_ids)):
        neighbors = np.argsort(similarity[i])[-min(k_neighbors, max(1, len(series_ids) - 1)):]
        for j in neighbors:
            if i != j:
                edges.append((i, int(j)))
                edges.append((int(j), i))
    edge_index = np.asarray(edges, dtype=np.int64).T if edges else np.empty((2, 0), dtype=np.int64)
    loops = np.arange(len(series_ids), dtype=np.int64)
    edge_index = np.concatenate([edge_index, np.vstack([loops, loops])], axis=1)
    return {
        "series_ids": series_ids,
        "node_features": node_x,
        "node_labels": node_y,
        "pattern_names": pattern_names,
        "pattern_to_index": pattern_index,
        "similarity": similarity,
        "edge_index": edge_index,
    }
