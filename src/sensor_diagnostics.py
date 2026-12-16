"""
sensor_diagnostics.py  –  Data-quality diagnostics for time-series sensor DataFrames.

This module is intentionally self-contained: it does NOT import steel_data,
skab_data, or any pipeline-specific module.  It depends only on utils and config
so it can be reused with any sensor DataFrame.

Typical usage
-------------
    from sensor_diagnostics import (
        SensorDiagnosticsConfig,
        run_diagnostics,
        summarize_diagnostics,
    )

    cfg = SensorDiagnosticsConfig(
        sensor_limits={"kw": (0.0, 5000.0), "pf": (0.0, 100.0)},
        frozen_window=8,
        spike_z_threshold=5.0,
        expected_interval_seconds=900.0,  # 15-minute data
    )
    results = run_diagnostics(df, cfg)
    summary = summarize_diagnostics(results)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from utils import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class DiagnosticResult:
    """Represents a single data-quality finding for one sensor / check."""

    sensor_name: str
    issue_type: str          # e.g. "missing_values", "out_of_range", "frozen", ...
    severity: str            # "LOW" | "MEDIUM" | "HIGH" | "CRITICAL"
    affected_rows: int
    affected_pct: float      # 0–100
    detected_at: str         # ISO-8601 timestamp of when diagnostics ran
    explanation: str
    recommended_action: str
    extra: dict = field(default_factory=dict)


@dataclass
class SensorDiagnosticsConfig:
    """Configuration for :func:`run_diagnostics`."""

    # sensor_name -> (min_valid, max_valid)
    sensor_limits: dict = field(default_factory=dict)

    # Consecutive identical readings that constitute a "frozen" sensor
    frozen_window: int = 8

    # Only flag frozen readings if the value is above this (avoids flagging true zeros)
    frozen_min_value: float = 0.0

    # Rolling z-score threshold for spike detection
    spike_z_threshold: float = 5.0

    # % of NaN rows above which the issue is CRITICAL (independent of severity ladder)
    max_missing_pct: float = 10.0

    # None = auto-detect from median gap
    expected_interval_seconds: Optional[float] = None

    # Gap > this multiple of the expected interval is flagged as a missing interval
    max_gap_multiplier: float = 3.0

    # Severity for duplicate-timestamp issues
    duplicate_timestamp_severity: str = "HIGH"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_NOW_SENTINEL = object()   # used to inject a fixed timestamp in tests


def _iso_now() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def _pct(count: int, total: int) -> float:
    if total == 0:
        return 0.0
    return round(count / total * 100, 4)


def _missing_severity(pct: float, max_missing_pct: float) -> str:
    if pct > max(max_missing_pct, 10.0):
        return "CRITICAL"
    if pct > 10.0:
        return "CRITICAL"
    if pct > 5.0:
        return "HIGH"
    if pct > 1.0:
        return "MEDIUM"
    return "LOW"


def _out_of_range_severity(pct: float) -> str:
    if pct > 5.0:
        return "CRITICAL"
    if pct > 1.0:
        return "HIGH"
    return "MEDIUM"


def _spike_severity(pct: float) -> str:
    if pct > 2.0:
        return "HIGH"
    if pct > 0.5:
        return "MEDIUM"
    return "LOW"


def _frozen_severity(n_runs: int) -> str:
    if n_runs > 5:
        return "CRITICAL"
    if n_runs >= 2:
        return "HIGH"
    return "MEDIUM"


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def _check_missing(df: pd.DataFrame, now: str,
                   config: SensorDiagnosticsConfig) -> list[DiagnosticResult]:
    results = []
    n = len(df)
    for col in df.columns:
        n_nan = int(df[col].isna().sum())
        if n_nan == 0:
            continue
        pct = _pct(n_nan, n)
        # Use the stricter of the two thresholds for CRITICAL escalation
        sev = _missing_severity(pct, config.max_missing_pct)
        results.append(DiagnosticResult(
            sensor_name=col,
            issue_type="missing_values",
            severity=sev,
            affected_rows=n_nan,
            affected_pct=pct,
            detected_at=now,
            explanation=(
                f"{col}: {n_nan} of {n} rows ({pct:.2f}%) are NaN."
            ),
            recommended_action=(
                "Investigate data source for gaps; consider interpolation or "
                "forward-fill with a maximum gap limit before modelling."
            ),
            extra={"total_rows": n},
        ))
    return results


def _check_negative(df: pd.DataFrame, now: str,
                    config: SensorDiagnosticsConfig) -> list[DiagnosticResult]:
    """Flag negative values for sensors whose valid min is >= 0."""
    results = []
    n = len(df)
    for col, (lo, hi) in config.sensor_limits.items():
        if lo < 0:
            continue          # sensor can legitimately be negative
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        n_neg = int((series < 0).sum())
        if n_neg == 0:
            continue
        pct = _pct(n_neg, n)
        results.append(DiagnosticResult(
            sensor_name=col,
            issue_type="negative",
            severity="HIGH",
            affected_rows=n_neg,
            affected_pct=pct,
            detected_at=now,
            explanation=(
                f"{col}: {n_neg} rows ({pct:.2f}%) are negative. "
                f"Valid range is [{lo}, {hi}]."
            ),
            recommended_action=(
                "Check sensor calibration or data ingestion pipeline for "
                "sign errors; remove or clamp before modelling."
            ),
            extra={"valid_min": lo, "valid_max": hi},
        ))
    return results


def _check_out_of_range(df: pd.DataFrame, now: str,
                        config: SensorDiagnosticsConfig) -> list[DiagnosticResult]:
    results = []
    n = len(df)
    for col, (lo, hi) in config.sensor_limits.items():
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        out = ((series < lo) | (series > hi)) & series.notna()
        n_out = int(out.sum())
        if n_out == 0:
            continue
        pct = _pct(n_out, n)
        sev = _out_of_range_severity(pct)
        results.append(DiagnosticResult(
            sensor_name=col,
            issue_type="out_of_range",
            severity=sev,
            affected_rows=n_out,
            affected_pct=pct,
            detected_at=now,
            explanation=(
                f"{col}: {n_out} rows ({pct:.2f}%) are outside [{lo}, {hi}]. "
                f"Actual range: [{float(series.min()):.3g}, {float(series.max()):.3g}]."
            ),
            recommended_action=(
                "Validate sensor calibration limits; cap or discard out-of-range "
                "values before modelling."
            ),
            extra={"valid_min": lo, "valid_max": hi,
                   "actual_min": float(series.min()),
                   "actual_max": float(series.max())},
        ))
    return results


def _check_frozen(df: pd.DataFrame, now: str,
                  config: SensorDiagnosticsConfig) -> list[DiagnosticResult]:
    """Detect runs of >= frozen_window identical consecutive values."""
    results = []
    n = len(df)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    for col in numeric_cols:
        series = df[col].values
        fw = config.frozen_window
        fmv = config.frozen_min_value

        # Find runs using consecutive-difference trick
        affected_mask = np.zeros(n, dtype=bool)
        run_count = 0
        i = 0
        while i < n:
            # Find the length of the current run starting at i
            j = i + 1
            while j < n and series[j] == series[i]:
                j += 1
            run_len = j - i
            if run_len >= fw and not (math.isnan(series[i]) if isinstance(series[i], float) else False) and series[i] > fmv:
                affected_mask[i:j] = True
                run_count += 1
            i = j

        n_affected = int(affected_mask.sum())
        if n_affected == 0:
            continue

        pct = _pct(n_affected, n)
        sev = _frozen_severity(run_count)
        results.append(DiagnosticResult(
            sensor_name=col,
            issue_type="frozen",
            severity=sev,
            affected_rows=n_affected,
            affected_pct=pct,
            detected_at=now,
            explanation=(
                f"{col}: {run_count} frozen run(s) detected "
                f"(≥{fw} consecutive identical values above {fmv}), "
                f"affecting {n_affected} rows ({pct:.2f}%)."
            ),
            recommended_action=(
                "Inspect sensor hardware for sticking; treat frozen intervals "
                "as missing data during modelling."
            ),
            extra={"frozen_runs": run_count, "frozen_window": fw,
                   "frozen_min_value": fmv},
        ))
    return results


def _check_spikes(df: pd.DataFrame, now: str,
                  config: SensorDiagnosticsConfig) -> list[DiagnosticResult]:
    """Detect spikes via rolling z-score."""
    results = []
    n = len(df)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    window = max(5, min(60, n // 10))

    for col in numeric_cols:
        series = df[col].copy()
        rolling_mean = series.rolling(window=window, min_periods=5, center=True).mean()
        rolling_std  = series.rolling(window=window, min_periods=5, center=True).std()

        # Avoid division by zero for flat segments
        rolling_std = rolling_std.replace(0, np.nan)
        z = (series - rolling_mean) / rolling_std

        spike_mask = z.abs() > config.spike_z_threshold
        n_spikes = int(spike_mask.sum())
        if n_spikes == 0:
            continue

        pct = _pct(n_spikes, n)
        sev = _spike_severity(pct)
        results.append(DiagnosticResult(
            sensor_name=col,
            issue_type="spike",
            severity=sev,
            affected_rows=n_spikes,
            affected_pct=pct,
            detected_at=now,
            explanation=(
                f"{col}: {n_spikes} spike(s) ({pct:.2f}%) with |z| > "
                f"{config.spike_z_threshold} (rolling window={window})."
            ),
            recommended_action=(
                "Inspect spikes for sensor noise, measurement errors, or genuine "
                "process events; apply median filtering or Winsorisation if noise."
            ),
            extra={"z_threshold": config.spike_z_threshold,
                   "rolling_window": window,
                   "max_z": float(z.abs().max())},
        ))
    return results


def _check_duplicate_timestamps(ts: pd.Series, now: str,
                                 config: SensorDiagnosticsConfig) -> list[DiagnosticResult]:
    n_dup = int(ts.duplicated().sum())
    if n_dup == 0:
        return []
    n = len(ts)
    pct = _pct(n_dup, n)
    return [DiagnosticResult(
        sensor_name="__timestamp__",
        issue_type="duplicate_timestamp",
        severity=config.duplicate_timestamp_severity,
        affected_rows=n_dup,
        affected_pct=pct,
        detected_at=now,
        explanation=(
            f"Timestamp index contains {n_dup} duplicate entries ({pct:.2f}%). "
            "This can cause incorrect resampling, sorting, and join operations."
        ),
        recommended_action=(
            "De-duplicate by keeping the last occurrence or by aggregating "
            "duplicates before further analysis."
        ),
        extra={"total_rows": n},
    )]


def _check_irregular_timestamps(ts: pd.Series, now: str,
                                 config: SensorDiagnosticsConfig) -> list[DiagnosticResult]:
    """Flag gaps that are more than max_gap_multiplier × expected interval."""
    if len(ts) < 2:
        return []

    ts_sorted = ts.sort_values()
    gaps_sec = ts_sorted.diff().dropna().dt.total_seconds()
    gaps_sec = gaps_sec[gaps_sec > 0]   # exclude duplicates from gap calculation

    if len(gaps_sec) == 0:
        return []

    if config.expected_interval_seconds is not None:
        expected = config.expected_interval_seconds
    else:
        expected = float(gaps_sec.median())

    if expected <= 0:
        return []

    threshold = expected * config.max_gap_multiplier
    large_gaps = gaps_sec[gaps_sec > threshold]
    n_gaps = len(large_gaps)
    if n_gaps == 0:
        return []

    if n_gaps <= 2:
        sev = "LOW"
    elif n_gaps <= 10:
        sev = "MEDIUM"
    else:
        sev = "HIGH"

    max_gap = float(large_gaps.max())
    return [DiagnosticResult(
        sensor_name="__timestamp__",
        issue_type="missing_interval",
        severity=sev,
        affected_rows=n_gaps,
        affected_pct=_pct(n_gaps, len(gaps_sec)),
        detected_at=now,
        explanation=(
            f"{n_gaps} gap(s) exceed {config.max_gap_multiplier:.1f}× the expected "
            f"interval ({expected:.0f}s). Largest gap: {max_gap:.0f}s."
        ),
        recommended_action=(
            "Investigate data-collection outages for each gap interval; fill with "
            "NaN and treat as missing data during modelling."
        ),
        extra={"expected_interval_seconds": expected,
               "threshold_seconds": threshold,
               "max_gap_seconds": max_gap,
               "n_large_gaps": n_gaps},
    )]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_diagnostics(
    df: pd.DataFrame,
    config: SensorDiagnosticsConfig,
    timestamp_col: Optional[str] = None,
) -> list[DiagnosticResult]:
    """
    Run all sensor data-quality checks on *df*.

    Parameters
    ----------
    df            : DataFrame of sensor readings (rows = observations).
    config        : :class:`SensorDiagnosticsConfig` with check parameters.
    timestamp_col : Name of a datetime column to use as timestamps.
                    If ``None`` the DataFrame index is used.

    Returns
    -------
    List of :class:`DiagnosticResult` — one entry per detected issue.
    Only checks that find at least one problem produce a result.
    """
    if df is None or len(df) == 0:
        logger.warning("run_diagnostics called on empty DataFrame; returning no results.")
        return []

    now = _iso_now()

    # Resolve timestamps
    if timestamp_col is not None:
        if timestamp_col not in df.columns:
            raise ValueError(
                f"timestamp_col='{timestamp_col}' not found in DataFrame columns: "
                f"{list(df.columns)}"
            )
        ts = pd.to_datetime(df[timestamp_col], errors="coerce")
        data_df = df.drop(columns=[timestamp_col])
    else:
        ts = pd.to_datetime(df.index, errors="coerce")
        ts = pd.Series(ts, index=df.index)
        data_df = df.copy()

    results: list[DiagnosticResult] = []

    # 1. Missing values
    results.extend(_check_missing(data_df, now, config))

    # 2. Negative values (for sensors with non-negative valid range)
    results.extend(_check_negative(data_df, now, config))

    # 3. Out-of-range
    results.extend(_check_out_of_range(data_df, now, config))

    # 4. Frozen sensor
    results.extend(_check_frozen(data_df, now, config))

    # 5. Spikes
    results.extend(_check_spikes(data_df, now, config))

    # 6. Duplicate timestamps
    results.extend(_check_duplicate_timestamps(ts, now, config))

    # 7. Irregular timestamps (missing intervals)
    results.extend(_check_irregular_timestamps(ts, now, config))

    logger.info(
        "run_diagnostics: %d issue(s) found across %d row(s), %d column(s).",
        len(results), len(df), len(data_df.columns),
    )
    return results


def summarize_diagnostics(results: list[DiagnosticResult]) -> dict:
    """
    Summarise a list of :class:`DiagnosticResult` objects.

    Returns
    -------
    dict with keys:
      - ``total``          : total number of diagnostic findings
      - ``by_severity``    : count per severity level
      - ``by_issue_type``  : count per issue type
      - ``sensors_affected``: sorted list of unique sensor names
    """
    severities = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    by_sev: dict[str, int] = {s: 0 for s in severities}
    by_type: dict[str, int] = {}
    sensors: set[str] = set()

    for r in results:
        by_sev[r.severity] = by_sev.get(r.severity, 0) + 1
        by_type[r.issue_type] = by_type.get(r.issue_type, 0) + 1
        sensors.add(r.sensor_name)

    return {
        "total": len(results),
        "by_severity": by_sev,
        "by_issue_type": by_type,
        "sensors_affected": sorted(sensors),
    }
