"""
steel_data.py  –  Load, clean, and feature-engineer the Steel Industry
                  Energy Consumption dataset.

This module has no side effects when imported; call load_steel() to get
the cleaned DataFrame with all derived columns.
"""

import logging
import os

import numpy as np
import pandas as pd

from config import STEEL_CSV, STEEL_INTERVAL_HOURS
from utils import get_logger, section

logger = get_logger(__name__)

# Column rename map  (raw name  →  short code-friendly name)
_RENAME = {
    "Usage_kWh":                             "kwh",
    "Lagging_Current_Reactive.Power_kVarh":  "kvarh_lag",
    "Leading_Current_Reactive_Power_kVarh":  "kvarh_lead",
    "CO2(tCO2)":                             "co2_t",
    "Lagging_Current_Power_Factor":          "pf_lag",
    "Leading_Current_Power_Factor":          "pf_lead",
    "NSM":                                   "nsm",
    "WeekStatus":                            "week_status",
    "Day_of_week":                           "day_name",
    "Load_Type":                             "load_type",
}

# Ordered list of expected columns (after rename)
EXPECTED_COLS = [
    "kwh", "kvarh_lag", "kvarh_lead", "co2_t",
    "pf_lag", "pf_lead", "nsm", "week_status", "day_name", "load_type",
]


def load_steel(csv_path: str = STEEL_CSV) -> pd.DataFrame:
    """
    Load, rename, timestamp-fix, and feature-enrich the steel CSV.

    Parameters
    ----------
    csv_path : path to Steel_industry_data.csv

    Returns
    -------
    DataFrame indexed by a cleaned datetime, columns described below.

    New columns added
    -----------------
    kw          average demand (kW) over the 15-min window
    kvar_lag    reactive power in kVAr (lagging)
    hour        0-23
    month       1-12
    dow         0=Monday … 6=Sunday
    week        ISO week number
    is_weekend  bool
    slot        "Weekday_HH:MM" or "Weekend_HH:MM" – used for baseline profile
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(
            f"Steel CSV not found at:\n  {csv_path}\n"
            "Update STEEL_CSV in src/config.py."
        )

    logger.info("Reading %s", csv_path)
    raw = pd.read_csv(csv_path)
    logger.info("Raw shape: %d rows × %d cols", *raw.shape)

    # Rename columns
    df = raw.rename(columns=_RENAME).copy()

    # Parse timestamp from the 'date' column
    df["timestamp"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")

    # -------------------------------------------------------------------
    # Known quirk: the 00:00 (NSM == 0) reading belongs to the END of the
    # previous day's last 15-min interval but carries the next day's date
    # in the original file.  We shift those rows forward by one day so
    # the index is monotonically increasing.
    # -------------------------------------------------------------------
    midnight_rows = int((df["nsm"] == 0).sum())
    df.loc[df["nsm"] == 0, "timestamp"] += pd.Timedelta(days=1)

    df = (df
          .sort_values("timestamp")
          .set_index("timestamp")
          .drop(columns=["date"]))

    if not df.index.is_monotonic_increasing:
        logger.warning("Timestamp index is NOT monotonically increasing after fix.")

    logger.info(
        "Midnight rows shifted: %d | Period: %s -> %s | Monotonic: %s",
        midnight_rows,
        df.index.min().date(),
        df.index.max().date(),
        df.index.is_monotonic_increasing,
    )

    # -------------------------------------------------------------------
    # Derived columns
    # -------------------------------------------------------------------
    df["kw"]         = df["kwh"] / STEEL_INTERVAL_HOURS   # avg demand (kW)
    df["kvar_lag"]   = df["kvarh_lag"] / STEEL_INTERVAL_HOURS
    df["hour"]       = df.index.hour
    df["month"]      = df.index.month
    df["dow"]        = df.index.day_of_week                 # 0=Mon
    df["week"]       = df.index.isocalendar().week.astype(int)
    df["is_weekend"] = df["week_status"] == "Weekend"
    df["slot"]       = df["week_status"] + "_" + df.index.strftime("%H:%M")

    logger.info("Feature-engineered shape: %d rows × %d cols", *df.shape)
    return df


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac:   float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split df chronologically into train / validation / test.
    test_frac is implicitly 1 - train_frac - val_frac.

    No shuffling; temporal order is preserved to avoid leakage.
    """
    n = len(df)
    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)

    train = df.iloc[:n_train]
    val   = df.iloc[n_train : n_train + n_val]
    test  = df.iloc[n_train + n_val :]

    logger.info(
        "Split: train %d rows (%s→%s), val %d rows (%s→%s), test %d rows (%s→%s)",
        len(train), train.index[0].date(), train.index[-1].date(),
        len(val),   val.index[0].date(),   val.index[-1].date(),
        len(test),  test.index[0].date(),  test.index[-1].date(),
    )
    return train, val, test
