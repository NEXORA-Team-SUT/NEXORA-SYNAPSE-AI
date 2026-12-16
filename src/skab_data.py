"""
skab_data.py  –  Load and prepare the SKAB (Skoltech Anomaly Benchmark) dataset.

SKAB structure
--------------
data/raw/skab/
    anomaly-free/anomaly-free.csv   – 9,405 normal rows, no label columns
    valve1/0.csv … 15.csv           – 16 files, anomaly + changepoint labels
    valve2/0.csv … 3.csv            –  4 files, anomaly + changepoint labels
    other/1.csv  … 14.csv           – 14 files, anomaly + changepoint labels

All files use ";" as separator and have column:
    datetime  Accelerometer1RMS  Accelerometer2RMS  Current  Pressure
    Temperature  Thermocouple  Voltage  Volume Flow RateRMS
Fault files additionally have: anomaly  changepoint

Sensor abbreviations used internally
--------------------------------------
  acc1   Accelerometer1RMS  (vibration, g)
  acc2   Accelerometer2RMS  (vibration, g)
  curr   Current            (A)
  pres   Pressure           (bar)
  temp   Temperature        (°C, motor body)
  therm  Thermocouple       (°C, fluid)
  volt   Voltage            (V)
  flow   Volume Flow RateRMS (L/min)
"""

import glob
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from config import SKAB_ROOT
from utils import get_logger

logger = get_logger(__name__)

SENSOR_COLS = [
    "acc1", "acc2", "curr", "pres", "temp", "therm", "volt", "flow"
]

_RAW_SENSOR_COLS = [
    "Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure",
    "Temperature", "Thermocouple", "Voltage", "Volume Flow RateRMS",
]

_RENAME = dict(zip(_RAW_SENSOR_COLS, SENSOR_COLS))


def _load_one(filepath: str, subset_name: str, file_id: str) -> pd.DataFrame:
    """Load a single SKAB CSV, parse timestamp, rename columns."""
    df = pd.read_csv(filepath, sep=";", parse_dates=["datetime"])
    df = df.rename(columns={"datetime": "timestamp"})
    df = df.rename(columns=_RENAME)
    df["subset"]  = subset_name
    df["file_id"] = file_id

    # anomaly-free files do not have label columns – add them as 0
    if "anomaly" not in df.columns:
        df["anomaly"]     = 0
        df["changepoint"] = 0
    else:
        df["anomaly"]     = df["anomaly"].astype(int)
        df["changepoint"] = df["changepoint"].astype(int)

    df = df.sort_values("timestamp").set_index("timestamp")
    return df


def load_all_skab(skab_root: str = SKAB_ROOT) -> pd.DataFrame:
    """
    Load all SKAB files and concatenate into one DataFrame.

    Returns
    -------
    DataFrame with columns: acc1, acc2, curr, pres, temp, therm, volt, flow,
                             anomaly, changepoint, subset, file_id.
    Index: datetime (not unique across subsets).
    """
    if not os.path.isdir(skab_root):
        raise FileNotFoundError(
            f"SKAB root not found: {skab_root}\n"
            "Update SKAB_ROOT in src/config.py."
        )

    frames = []

    for subset in ["anomaly-free", "valve1", "valve2", "other"]:
        subset_path = os.path.join(skab_root, subset)
        csv_files   = sorted(glob.glob(os.path.join(subset_path, "*.csv")))
        for fp in csv_files:
            file_id = Path(fp).stem
            try:
                df_one = _load_one(fp, subset, file_id)
                frames.append(df_one)
                logger.debug("Loaded %s/%s: %d rows, anomaly=%.1f%%",
                             subset, file_id, len(df_one),
                             df_one["anomaly"].mean() * 100)
            except Exception as e:
                logger.warning("Failed to load %s: %s", fp, e)

    if not frames:
        raise RuntimeError("No SKAB files loaded.")

    combined = pd.concat(frames, axis=0)
    logger.info(
        "SKAB combined: %d rows | %d files | anomaly rate %.2f%%",
        len(combined),
        len(frames),
        combined["anomaly"].mean() * 100,
    )
    return combined


def load_skab_subset(subset_name: str, skab_root: str = SKAB_ROOT) -> pd.DataFrame:
    """Load all files from one SKAB subset (anomaly-free, valve1, valve2, other)."""
    subset_path = os.path.join(skab_root, subset_name)
    csv_files   = sorted(glob.glob(os.path.join(subset_path, "*.csv")))
    frames      = []
    for fp in csv_files:
        file_id = Path(fp).stem
        frames.append(_load_one(fp, subset_name, file_id))
    if not frames:
        raise FileNotFoundError(f"No CSV files in {subset_path}")
    df = pd.concat(frames, axis=0)
    logger.info("Subset '%s': %d rows from %d files", subset_name, len(df), len(frames))
    return df


def get_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-file summary statistics."""
    rows = []
    for (subset, file_id), grp in df.groupby(["subset", "file_id"]):
        rows.append({
            "subset":        subset,
            "file_id":       file_id,
            "n_rows":        len(grp),
            "anomaly_rows":  int(grp["anomaly"].sum()),
            "anomaly_pct":   round(grp["anomaly"].mean() * 100, 2),
            "start":         str(grp.index.min()),
            "end":           str(grp.index.max()),
        })
    return pd.DataFrame(rows).sort_values(["subset", "file_id"])
