"""Reusable research plots for model comparisons and per-series predictions."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd


def plot_model_comparison(metrics: pd.DataFrame, metric: str = "RMSE", ax=None):
    """Draw a sorted horizontal leaderboard for one metric column."""
    if metric not in metrics.columns or "model" not in metrics.columns:
        raise ValueError("metrics must contain 'model' and the requested metric")
    if ax is None:
        _, ax = plt.subplots(figsize=(10, max(4, 0.4 * len(metrics))))
    ordered = metrics.sort_values(metric, ascending=(metric != "R2"))
    ax.barh(ordered["model"], ordered[metric], color="#168f83", edgecolor="#17324d")
    ax.set_xlabel(metric + (" (lower is better)" if metric != "R2" else " (higher is better)"))
    ax.invert_yaxis()
    return ax


def plot_actual_vs_predicted(frame: pd.DataFrame, prediction_column: str, actual_column: str = "sales_units", ax=None):
    """Plot ordered actual and predicted values for one series."""
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4))
    ordered = frame.sort_values("date")
    ax.plot(ordered["date"], ordered[actual_column], label="Actual", color="#2563eb", linewidth=1.4)
    ax.plot(ordered["date"], ordered[prediction_column], label="Predicted", color="#e76f23", linewidth=1.3)
    ax.set_ylabel(actual_column)
    ax.legend()
    return ax
