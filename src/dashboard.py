"""Saved experiment data and interactive charts for the Gradio dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _scores(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = actual - predicted
    mse = float(np.mean(error**2))
    denom = (np.abs(actual) + np.abs(predicted)) / 2
    valid = denom > 0
    smape = float(100 * np.mean(np.abs(error[valid]) / denom[valid])) if valid.any() else 0.0
    total = float(np.sum((actual - actual.mean()) ** 2))
    return {
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(np.mean(np.abs(error))),
        "R²": float(1 - np.sum(error**2) / total) if total else float("nan"),
        "sMAPE (%)": smape,
    }


def load_dashboard_data(project_root: str | Path | None = None) -> dict[str, Any]:
    """Load baseline, final DAR and ablation predictions without training models."""
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
    results = root / "results"
    predictions_path = results / "predictions" / "03_predictions.npz"
    timeline_path = results / "experiments" / "06_dar_timeline.csv"
    summary_path = results / "experiments" / "07_final_summary.json"
    for required in (predictions_path, timeline_path, summary_path):
        if not required.is_file():
            raise FileNotFoundError(f"Dashboard input is missing: {required}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    timeline = pd.read_csv(timeline_path, parse_dates=["date"]).sort_values("_global_idx").reset_index(drop=True)
    actual = timeline["actual"].to_numpy(dtype=float)
    models: dict[str, np.ndarray] = {}
    baseline_type: dict[str, str] = {}

    with np.load(predictions_path, allow_pickle=False) as saved:
        saved_actual = np.asarray(saved["y_test"], dtype=float).reshape(-1)
        for key in saved.files:
            if key.endswith("__test"):
                name = key.removesuffix("__test").replace("_", " ")
                models[name] = np.asarray(saved[key], dtype=float).reshape(-1)
                baseline_type[name] = "Online baseline" if name.startswith("Online ") else "Traditional baseline"

    if len(actual) != len(saved_actual) or not np.allclose(actual, saved_actual, rtol=1e-7, atol=1e-7):
        raise ValueError("Baseline predictions and DAR timeline do not align on test targets")

    adaptive_files = {
        "DAR (full)": "07_dar_preds.npy",
        "DAR (no Q-learning)": "07_dar_no_ql_preds.npy",
        "DAR (no GNN)": "07_dar_no_gnn_preds.npy",
        "DAR (no pattern)": "07_dar_no_pattern_preds.npy",
    }
    for name, filename in adaptive_files.items():
        path = results / "predictions" / filename
        if not path.is_file():
            if name == "DAR (full)":
                raise FileNotFoundError(f"Final DAR prediction file is missing: {path}")
            continue
        prediction = np.asarray(np.load(path, allow_pickle=False), dtype=float).reshape(-1)
        if len(prediction) != len(actual):
            raise ValueError(f"{filename} has {len(prediction)} values; expected {len(actual)}")
        models[name] = prediction
        baseline_type[name] = "Adaptive regression"

    for name, values in models.items():
        if len(values) != len(actual):
            raise ValueError(f"{name} has {len(values)} predictions; expected {len(actual)}")
        timeline[name] = values

    rows = []
    for name, values in models.items():
        rows.append({"Model": name, "Group": baseline_type[name], **_scores(actual, values)})
    metrics = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    return {"root": root, "summary": summary, "timeline": timeline, "metrics": metrics, "models": list(models)}


def leaderboard_figure(data: dict[str, Any]):
    """Plot all traditional and adaptive models by held-out RMSE."""
    import plotly.express as px

    frame = data["metrics"].sort_values("RMSE", ascending=True)
    fig = px.bar(
        frame,
        x="RMSE",
        y="Model",
        color="Group",
        orientation="h",
        text="RMSE",
        color_discrete_map={
            "Traditional baseline": "#4169e1",
            "Online baseline": "#7c5ce7",
            "Adaptive regression": "#00a78e",
        },
    )
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False)
    fig.update_layout(
        template="plotly_white", height=max(380, len(frame) * 38),
        margin={"l": 22, "r": 60, "t": 22, "b": 32},
        xaxis_title="RMSE · lower is better", yaxis_title="", legend_title="Model group",
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def prediction_figure(data: dict[str, Any], selected_models: list[str] | None, series: str):
    """Draw actual sales against selected saved predictions, by series or overall."""
    import plotly.graph_objects as go

    models = [name for name in (selected_models or []) if name in data["models"]]
    if not models:
        models = ["DAR (full)"] if "DAR (full)" in data["models"] else data["models"][:1]
    frame = data["timeline"]
    if series != "All series":
        frame = frame.loc[frame["series_id"].astype(str) == str(series)]
    frame = frame.sort_values(["date", "series_id"])
    fig = go.Figure()
    if series == "All series":
        frame = frame.groupby("date", as_index=False)[["actual", *models]].mean()
        title = "Daily mean sales · all series"
    else:
        title = f"Actual vs predicted · {series}"
    fig.add_trace(go.Scatter(x=frame["date"], y=frame["actual"], name="Actual", mode="lines",
                             line={"color": "#f97316", "width": 3}))
    for name in models:
        color = "#00a78e" if name.startswith("DAR") else None
        fig.add_trace(go.Scatter(x=frame["date"], y=frame[name], name=name, mode="lines",
                                 line={"color": color, "width": 2} if color else {"width": 1.7}))
    fig.update_layout(template="plotly_white", title=title, height=440, hovermode="x unified",
                      margin={"l": 20, "r": 22, "t": 62, "b": 22}, legend={"orientation": "h", "y": 1.12})
    fig.update_xaxes(title="Date", showgrid=False)
    fig.update_yaxes(title="Sales units", gridcolor="#e8edf3")
    return fig


def error_figure(data: dict[str, Any], selected_models: list[str] | None):
    """Plot daily mean absolute error for selected saved prediction streams."""
    import plotly.graph_objects as go

    models = [name for name in (selected_models or []) if name in data["models"]]
    if not models:
        models = ["DAR (full)"] if "DAR (full)" in data["models"] else data["models"][:1]
    frame = data["timeline"]
    fig = go.Figure()
    for name in models:
        daily_error = (frame["actual"] - frame[name]).abs().groupby(frame["date"]).mean()
        fig.add_trace(go.Scatter(x=daily_error.index, y=daily_error.values, name=name, mode="lines"))
    fig.update_layout(template="plotly_white", title="Daily mean absolute error", height=400,
                      hovermode="x unified", margin={"l": 20, "r": 20, "t": 58, "b": 20},
                      legend={"orientation": "h", "y": 1.12})
    fig.update_xaxes(title="Date", showgrid=False)
    fig.update_yaxes(title="Mean absolute error", gridcolor="#e8edf3")
    return fig
