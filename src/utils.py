"""
utils.py  –  Shared helper functions used by both steel and SKAB pipelines.
"""

import logging
import os
import sys
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a logger that writes to stdout with a consistent format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        import sys, io
        # Use a UTF-8 StreamHandler so Unicode characters in messages (e.g. →)
        # do not crash the Windows cp1252 terminal.
        stream = sys.stdout
        if hasattr(stream, "buffer"):
            stream = io.TextIOWrapper(stream.buffer, encoding="utf-8", errors="replace")
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
            datefmt="%H:%M:%S",
        ))
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean absolute error."""
    mask = ~(np.isnan(actual) | np.isnan(predicted))
    return float(np.mean(np.abs(actual[mask] - predicted[mask])))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Root mean squared error."""
    mask = ~(np.isnan(actual) | np.isnan(predicted))
    err = actual[mask] - predicted[mask]
    return float(np.sqrt(np.mean(err ** 2)))


def mape(actual: np.ndarray, predicted: np.ndarray, zero_threshold: float = 0.1) -> float:
    """
    Mean absolute percentage error.

    Rows where |actual| < zero_threshold are excluded to avoid division by near-zero
    values inflating the metric. The exclusion count is returned separately via the
    companion function mape_safe.
    """
    mask = (np.abs(actual) >= zero_threshold) & ~(np.isnan(actual) | np.isnan(predicted))
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100.0)


def mape_safe(actual: np.ndarray, predicted: np.ndarray, zero_threshold: float = 0.1):
    """
    Returns (mape_value, n_excluded) where n_excluded is the count of rows dropped
    because |actual| < zero_threshold.
    """
    mask_valid  = ~(np.isnan(actual) | np.isnan(predicted))
    mask_nonzero = np.abs(actual) >= zero_threshold
    n_excluded = int((mask_valid & ~mask_nonzero).sum())
    mape_val = mape(actual, predicted, zero_threshold)
    return mape_val, n_excluded


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: str) -> str:
    """Create directory (and parents) if it doesn't exist. Return path."""
    os.makedirs(path, exist_ok=True)
    return path


def save_csv(df: pd.DataFrame, directory: str, filename: str) -> str:
    """Save a DataFrame to CSV, creating the directory if needed."""
    ensure_dir(directory)
    path = os.path.join(directory, filename)
    df.to_csv(path)
    return path


# ---------------------------------------------------------------------------
# Pretty printing
# ---------------------------------------------------------------------------

def section(title: str, width: int = 72) -> None:
    """Print a visible section header."""
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def subsection(title: str, width: int = 72) -> None:
    """Print a subsection header."""
    print("\n" + "-" * width)
    print(f"  {title}")
    print("-" * width)
