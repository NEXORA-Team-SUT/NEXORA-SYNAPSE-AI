"""
steel_features.py  –  Time-based feature engineering for the steel energy
                      forecasting model.

All features are derived purely from the timestamp and the history of the
target variable (lagged values).  No contemporaneous sensor readings are
used as inputs because, in a live deployment, those would not be available
at forecast time.

Call build_features(df) to get the feature matrix X and target series y.
"""

import numpy as np
import pandas as pd

from utils import get_logger

logger = get_logger(__name__)


# Lag steps (in 15-min intervals)
LAG_STEPS = [1, 2, 3, 4, 8, 12, 96, 192, 672]
# Rolling-window sizes (in 15-min intervals)
ROLL_WINDOWS = [4, 8, 96, 672]


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build the feature matrix X and target series y from the steel DataFrame.

    Parameters
    ----------
    df : DataFrame returned by load_steel()

    Returns
    -------
    X : DataFrame with lag, rolling-stat, and calendar features.
        Rows with NaN (caused by lags at the start) are dropped.
    y : Series (kwh) aligned with X.

    Feature groups
    --------------
    Calendar
        hour, dow, month, week, is_weekend (bool as int), sin/cos encodings
        of hour and day-of-week (avoids discontinuity at hour 23 → 0)

    Lag features
        kwh at t-1, t-2, t-3, t-4, t-8, t-12
        kwh at t-96  (same time yesterday)
        kwh at t-192 (same time two days ago)
        kwh at t-672 (same time last week)

    Rolling statistics  (mean, std, max)
        rolling window over 1h (4 steps), 2h (8), 24h (96), 7d (672)

    Load-type dummies (lagged by 1 step to avoid leakage)
        load_type_lag1 as three binary columns
    """
    feat = pd.DataFrame(index=df.index)

    # -----------------------------------------------------------------------
    # Calendar features
    # -----------------------------------------------------------------------
    feat["hour"]       = df.index.hour
    feat["dow"]        = df.index.day_of_week
    feat["month"]      = df.index.month
    feat["week"]       = df.index.isocalendar().week.astype(int)
    feat["is_weekend"] = df["is_weekend"].astype(int)
    feat["nsm"]        = df["nsm"]     # seconds-since-midnight – already in data

    # Circular (sin/cos) encoding
    feat["hour_sin"]  = np.sin(2 * np.pi * feat["hour"]  / 24)
    feat["hour_cos"]  = np.cos(2 * np.pi * feat["hour"]  / 24)
    feat["dow_sin"]   = np.sin(2 * np.pi * feat["dow"]   / 7)
    feat["dow_cos"]   = np.cos(2 * np.pi * feat["dow"]   / 7)
    feat["month_sin"] = np.sin(2 * np.pi * (feat["month"] - 1) / 12)
    feat["month_cos"] = np.cos(2 * np.pi * (feat["month"] - 1) / 12)

    # -----------------------------------------------------------------------
    # Lag features
    # -----------------------------------------------------------------------
    for lag in LAG_STEPS:
        feat[f"kwh_lag{lag}"] = df["kwh"].shift(lag)

    # -----------------------------------------------------------------------
    # Rolling statistics  (computed on the kwh series, then shifted by 1 to
    # avoid using the current value itself)
    # -----------------------------------------------------------------------
    for w in ROLL_WINDOWS:
        roll = df["kwh"].shift(1).rolling(window=w, min_periods=max(1, w // 2))
        feat[f"roll_mean_{w}"] = roll.mean()
        feat[f"roll_std_{w}"]  = roll.std()
        feat[f"roll_max_{w}"]  = roll.max()

    # -----------------------------------------------------------------------
    # Lagged load-type dummies  (categorical → int, shifted 1 step)
    # -----------------------------------------------------------------------
    lt_dummies = pd.get_dummies(df["load_type"], prefix="lt").shift(1).astype(float)
    feat = pd.concat([feat, lt_dummies], axis=1)

    # -----------------------------------------------------------------------
    # Target
    # -----------------------------------------------------------------------
    y = df["kwh"]

    # Drop rows that are NaN in any feature (initial lag warm-up rows)
    valid = feat.notna().all(axis=1)
    n_dropped = int((~valid).sum())
    logger.info("Feature matrix: %d rows, %d features (%d dropped for NaN warm-up)",
                valid.sum(), feat.shape[1], n_dropped)

    return feat[valid].copy(), y[valid].copy()
