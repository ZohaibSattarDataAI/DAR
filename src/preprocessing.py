"""Chronological splitting and train-fitted matrix preparation from notebook 03."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "sales_units"
EXCLUDED = {
    "date", TARGET, "revenue", "synthetic_anomaly_flag",
    "regime_change_day_1", "regime_change_day_2", "split", "rank_in_series",
}
DEFAULT_CATEGORICAL = ("store_id", "product_id", "pattern_type", "series_id")


def make_chrono_split(df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15) -> pd.DataFrame:
    """Assign chronological train/validation/test partitions within each series."""
    if train_frac <= 0 or val_frac <= 0 or train_frac + val_frac >= 1:
        raise ValueError("train_frac and val_frac must be positive and sum to less than one")
    out = df.sort_values(["series_id", "date"]).reset_index(drop=True).copy()
    out["rank_in_series"] = out.groupby("series_id").cumcount()
    size = out.groupby("series_id")["date"].transform("size")
    train_end = (size * train_frac).astype(int)
    val_end = (size * (train_frac + val_frac)).astype(int)
    out["split"] = np.where(out["rank_in_series"] < train_end, "train",
                     np.where(out["rank_in_series"] < val_end, "val", "test"))
    return out


def lag_rolling_columns(columns: Sequence[str]) -> list[str]:
    """Return precomputed lag and rolling columns used by the notebooks."""
    return [name for name in columns if "_lag_" in name or "_roll_" in name]


@dataclass
class FeatureMatrices:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    train_numeric: np.ndarray
    validation_numeric: np.ndarray
    test_numeric: np.ndarray
    train_categorical: np.ndarray
    validation_categorical: np.ndarray
    test_categorical: np.ndarray
    y_train: np.ndarray
    y_validation: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler
    encoder: OneHotEncoder
    numeric_columns: list[str]
    categorical_columns: list[str]


def prepare_feature_matrices(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    categorical_columns: Sequence[str] = DEFAULT_CATEGORICAL,
) -> FeatureMatrices:
    """Fit numeric scaling and one-hot encoding on train, then transform all splits."""
    feature_pool = [c for c in train.columns if c not in EXCLUDED]
    cat_cols = [c for c in categorical_columns if c in feature_pool]
    num_cols = [c for c in feature_pool if c not in cat_cols]
    scaler = StandardScaler()
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    x_train_num = scaler.fit_transform(train[num_cols].to_numpy())
    x_val_num = scaler.transform(validation[num_cols].to_numpy())
    x_test_num = scaler.transform(test[num_cols].to_numpy())
    x_train_cat = encoder.fit_transform(train[cat_cols].astype(str))
    x_val_cat = encoder.transform(validation[cat_cols].astype(str))
    x_test_cat = encoder.transform(test[cat_cols].astype(str))
    return FeatureMatrices(
        train=np.hstack([x_train_num, x_train_cat]),
        validation=np.hstack([x_val_num, x_val_cat]),
        test=np.hstack([x_test_num, x_test_cat]),
        train_numeric=x_train_num,
        validation_numeric=x_val_num,
        test_numeric=x_test_num,
        train_categorical=x_train_cat,
        validation_categorical=x_val_cat,
        test_categorical=x_test_cat,
        y_train=train[TARGET].to_numpy(dtype=float),
        y_validation=validation[TARGET].to_numpy(dtype=float),
        y_test=test[TARGET].to_numpy(dtype=float),
        scaler=scaler,
        encoder=encoder,
        numeric_columns=num_cols,
        categorical_columns=cat_cols,
    )


def load_artifacts_and_splits(data_path, artifacts_dir):
    """Rebuild the notebook 06 train/test matrices from the saved NB03 bundle."""
    import json
    import joblib

    artifacts_dir = Path(artifacts_dir)
    preprocessor = joblib.load(artifacts_dir / "03_preprocessor.joblib")
    q_table = np.load(artifacts_dir / "05_q_table.npy", allow_pickle=False)
    q_config = json.loads((artifacts_dir / "05_q_config.json").read_text(encoding="utf-8"))
    current_model = json.loads((artifacts_dir / "05_current_model.json").read_text(encoding="utf-8"))
    with np.load(artifacts_dir / "03_predictions.npz", allow_pickle=True) as predictions:
        y_test = np.asarray(predictions["y_test"], dtype=np.float64).reshape(-1)

    frame = pd.read_csv(data_path, parse_dates=["date"])
    frame = frame.sort_values(["series_id", "date"]).reset_index(drop=True)
    rank = frame.groupby("series_id").cumcount()
    size = frame.groupby("series_id")["date"].transform("size")
    frame["split"] = np.where(rank < (size * 0.70).astype(int), "train",
                      np.where(rank < (size * 0.85).astype(int), "val", "test"))
    lag_cols = preprocessor["lag_roll_cols"]
    df_train = frame.loc[(frame["split"] == "train") & (~frame[lag_cols].isna().any(axis=1))].reset_index(drop=True)
    df_test = frame.loc[frame["split"] == "test"].sort_values(["date", "series_id"]).reset_index(drop=True)
    df_test["_global_idx"] = np.arange(len(df_test))

    def build_matrix(part):
        numeric = preprocessor["scaler"].transform(part[preprocessor["numeric_cols"]].to_numpy())
        categorical = preprocessor["ohe"].transform(part[preprocessor["categorical_cols"]].astype(str))
        if hasattr(categorical, "toarray"):
            categorical = categorical.toarray()
        return np.hstack([numeric, categorical]).astype(np.float64)

    X_train, X_test = build_matrix(df_train), build_matrix(df_test)
    y_train = df_train["sales_units"].to_numpy(dtype=np.float64)
    if not (len(X_test) == len(y_test) == len(df_test)):
        raise ValueError("Saved test predictions do not align with the reconstructed test split")
    return preprocessor, q_config, q_table, current_model, df_train, df_test, X_train, X_test, y_train, y_test
