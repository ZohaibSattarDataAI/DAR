"""Feature discovery helpers for the dataset's precomputed temporal features."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from .preprocessing import EXCLUDED


def identify_temporal_features(columns: Sequence[str]) -> list[str]:
    """Identify the lag and rolling statistics already present in the source CSV."""
    return [name for name in columns if "_lag_" in name or "_roll_" in name]


def model_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Return model inputs while excluding targets, leakage labels and split fields."""
    return [name for name in frame.columns if name not in EXCLUDED]

