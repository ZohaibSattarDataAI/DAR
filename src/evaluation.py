"""Regression metrics and baseline-versus-DAR leaderboard assembly."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

METRIC_COLS = ("MAE", "RMSE", "R2", "sMAPE")


def _aligned(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    actual = np.asarray(y_true, dtype=np.float64).reshape(-1)
    predicted = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if actual.shape != predicted.shape:
        raise ValueError(f"Shape mismatch: y={actual.shape}, p={predicted.shape}")
    return actual, predicted


def smape(y_true, y_pred) -> float:
    actual, predicted = _aligned(y_true, y_pred)
    denominator = 0.5 * (np.abs(actual) + np.abs(predicted))
    valid = denominator > 0
    return 0.0 if not valid.any() else float(100 * np.mean(np.abs(predicted[valid] - actual[valid]) / denominator[valid]))


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    actual, predicted = _aligned(y_true, y_pred)
    mse = float(mean_squared_error(actual, predicted))
    return {"MAE": float(mean_absolute_error(actual, predicted)), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R2": float(r2_score(actual, predicted)),
            "sMAPE": smape(actual, predicted)}


def evaluate(y_true, y_pred, model_name: str, split_name: str) -> dict[str, float | str]:
    return {"model": model_name, "split": split_name, **compute_metrics(y_true, y_pred)}


def build_leaderboard(dar_metrics: dict[str, float], baseline_csv: str | Path,
                      model_label: str = "DAR (full)") -> pd.DataFrame:
    columns = ["model", *METRIC_COLS]
    path = Path(baseline_csv)
    if path.exists():
        base = pd.read_csv(path)
        traditional = base.loc[base["split"] == "test", columns].copy()
    else:
        traditional = pd.DataFrame(columns=columns)
    row = {"model": model_label, **{name: dar_metrics[name] for name in METRIC_COLS}}
    board = pd.concat([traditional, pd.DataFrame([row])], ignore_index=True)
    board = board.sort_values("RMSE", kind="mergesort").reset_index(drop=True)
    board.insert(0, "rank", np.arange(1, len(board) + 1))
    return board


def resolve_predictions(predictions, cache_path: str | Path) -> np.ndarray:
    """Use supplied predictions or load the saved NumPy cache."""
    if predictions is not None:
        return np.asarray(predictions, dtype=np.float64).reshape(-1)
    path = Path(cache_path)
    if path.is_file():
        return np.asarray(np.load(path, allow_pickle=False), dtype=np.float64).reshape(-1)
    raise FileNotFoundError(f"No predictions supplied and cache is missing: {path}")


@dataclass(frozen=True)
class EvaluationConfig:
    results_dir: Path = Path("results")
    artifacts_dir: Path = Path("artifacts")
    baseline_filename: str = "03_baseline_results.csv"
    preds_cache_filename: str = "06_dar_test_preds.npy"
    metrics_filename: str = "06_dar_metrics.json"
    leaderboard_filename: str = "06_dar_vs_baselines.csv"
    model_label: str = "DAR (full)"


def evaluate_and_save_dar(y_test, dar_preds, config: EvaluationConfig = EvaluationConfig()):
    """Evaluate DAR predictions and write the metrics JSON and ranked CSV."""
    results_dir, artifacts_dir = Path(config.results_dir), Path(config.artifacts_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    metrics = compute_metrics(y_test, dar_preds)
    leaderboard = build_leaderboard(metrics, results_dir / config.baseline_filename, config.model_label)
    (artifacts_dir / config.metrics_filename).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    leaderboard.to_csv(results_dir / config.leaderboard_filename, index=False)
    return metrics, leaderboard
