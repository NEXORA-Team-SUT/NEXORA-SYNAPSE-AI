"""
steel_peak_alerts.py  –  Configurable peak-load detection and alert generation
                         for the Steel Industry Energy dataset.

Design
------
1. Compute a historical baseline using ONLY the training split (no look-ahead).
2. Apply configurable thresholds (multiples of P95) to the full dataset.
3. Classify each peak alert by severity: LOW / MEDIUM / HIGH / CRITICAL.
4. Generate a human-readable explanation for each alert.
5. Save alert table to reports/steel/peak_alerts.csv.

Run standalone:
    python src/steel_peak_alerts.py
"""

import os
import logging

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    STEEL_TRAIN_FRAC, STEEL_VAL_FRAC, STEEL_PEAK_PERCENTILE,
    PEAK_ALERT_LOW, PEAK_ALERT_MEDIUM, PEAK_ALERT_HIGH, PEAK_ALERT_CRITICAL,
    STEEL_REPORTS_DIR, STEEL_FIGS_DIR,
)
from steel_data import load_steel
from utils import get_logger, section, ensure_dir, save_csv

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Severity classification
# ---------------------------------------------------------------------------

def classify_severity(kw: float, baseline_p95: float) -> str:
    """
    Assign an alert severity based on how far kw exceeds the P95 baseline.

    Parameters
    ----------
    kw           : instantaneous average demand (kW) for the 15-min interval
    baseline_p95 : P95 kW demand computed from the training split only

    Returns
    -------
    "NORMAL" | "LOW" | "MEDIUM" | "HIGH" | "CRITICAL"
    """
    ratio = kw / baseline_p95 if baseline_p95 > 0 else 0.0
    if ratio >= PEAK_ALERT_CRITICAL:
        return "CRITICAL"
    if ratio >= PEAK_ALERT_HIGH:
        return "HIGH"
    if ratio >= PEAK_ALERT_MEDIUM:
        return "MEDIUM"
    if ratio >= PEAK_ALERT_LOW:
        return "LOW"
    return "NORMAL"


def build_explanation(row: pd.Series, baseline_p95: float,
                      hourly_means: pd.Series) -> str:
    """
    Generate a short natural-language explanation for a peak alert.

    Parameters
    ----------
    row          : one row of the alert DataFrame
    baseline_p95 : P95 from the training split
    hourly_means : mean kW by hour of day (from training data)
    """
    ratio     = row["kw"] / baseline_p95
    hour_mean = hourly_means.get(int(row["hour"]), float("nan"))
    hour_dev  = (row["kw"] - hour_mean) / hour_mean * 100 if hour_mean > 0 else float("nan")

    parts = [
        f"Demand {row['kw']:.1f} kW is {ratio:.2f}× the P95 baseline ({baseline_p95:.1f} kW).",
        f"Load type: {row['load_type']}.",
        f"Day: {row['day_name']}, Hour {int(row['hour']):02d}:00.",
    ]
    if not np.isnan(hour_dev):
        parts.append(
            f"This hour's historical mean is {hour_mean:.1f} kW "
            f"({'%.1f' % hour_dev}% above average)."
            if hour_dev >= 0 else
            f"This hour's historical mean is {hour_mean:.1f} kW "
            f"({'%.1f' % abs(hour_dev)}% below average – unusual peak for this hour)."
        )
    return "  ".join(parts)


# ---------------------------------------------------------------------------
# Main detector
# ---------------------------------------------------------------------------

def run_peak_alerts(
    threshold_percentile: int = STEEL_PEAK_PERCENTILE,
) -> pd.DataFrame:
    """
    Detect peak-load events, classify severity, generate explanations.

    Returns the full alert DataFrame.
    """
    ensure_dir(STEEL_REPORTS_DIR)
    ensure_dir(STEEL_FIGS_DIR)

    section("STEEL PEAK-LOAD DETECTION  –  NEXORA SYNAPSE Phase 1")

    df = load_steel()

    # ------------------------------------------------------------------
    # Training-split baseline (no leakage into val/test)
    # ------------------------------------------------------------------
    # Alignment fix: the feature matrix drops the first 672 rows (lag warm-up)
    # before training the forecaster.  To keep n_train consistent between the
    # forecaster and peak-alert modules, we apply the same 672-row offset here
    # before computing the split fraction.  Without this, n_train would be
    # derived from 35,040 raw rows instead of the 34,368 feature-matrix rows,
    # causing a 471-row mismatch in the training boundary.
    N_DROP_LAG_WARMUP = 672          # longest lag step (must match forecaster)
    aligned_df = df.iloc[N_DROP_LAG_WARMUP:]
    n_train    = int(len(aligned_df) * STEEL_TRAIN_FRAC)
    train      = aligned_df.iloc[:n_train]

    baseline_p95   = float(np.percentile(train["kw"], threshold_percentile))
    baseline_mean  = float(train["kw"].mean())
    hourly_means   = train.groupby("hour")["kw"].mean()

    logger.info("Training P%d threshold: %.1f kW  (from %d training rows)",
                threshold_percentile, baseline_p95, n_train)
    logger.info("Training mean demand  : %.1f kW", baseline_mean)

    # Severity threshold values
    thr_low      = baseline_p95 * PEAK_ALERT_LOW
    thr_medium   = baseline_p95 * PEAK_ALERT_MEDIUM
    thr_high     = baseline_p95 * PEAK_ALERT_HIGH
    thr_critical = baseline_p95 * PEAK_ALERT_CRITICAL

    print(f"\n  Thresholds derived from training P{threshold_percentile} = {baseline_p95:.1f} kW:")
    print(f"    LOW      : >= {thr_low:.1f} kW  ({PEAK_ALERT_LOW:.0%} x baseline)")
    print(f"    MEDIUM   : >= {thr_medium:.1f} kW  ({PEAK_ALERT_MEDIUM:.0%} x baseline)")
    print(f"    HIGH     : >= {thr_high:.1f} kW  ({PEAK_ALERT_HIGH:.0%} x baseline)")
    print(f"    CRITICAL : >= {thr_critical:.1f} kW  ({PEAK_ALERT_CRITICAL:.0%} x baseline)")

    # ------------------------------------------------------------------
    # Apply detection to full dataset
    # ------------------------------------------------------------------
    df["baseline_p95"] = baseline_p95
    df["ratio"]        = df["kw"] / baseline_p95
    df["severity"]     = df["kw"].apply(classify_severity, args=(baseline_p95,))

    # Build explanation only for alerted rows
    alert_mask = df["severity"] != "NORMAL"
    alerts     = df[alert_mask].copy()

    alerts["explanation"] = alerts.apply(
        build_explanation, axis=1, args=(baseline_p95, hourly_means)
    )

    section_counts = alerts["severity"].value_counts()
    print(f"\n  Total alerts: {len(alerts):,} out of {len(df):,} readings")
    print(f"  Severity breakdown:")
    for sev in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
        count = section_counts.get(sev, 0)
        pct   = count / len(df) * 100
        print(f"    {sev:8s}: {count:5,}  ({pct:.2f}% of all readings)")

    print("\nTop 10 CRITICAL / HIGH alerts:")
    top = alerts[alerts["severity"].isin(["CRITICAL", "HIGH"])].nlargest(10, "kw")
    if len(top) > 0:
        print(top[["kw", "ratio", "severity", "load_type", "day_name", "explanation"]].to_string())
    else:
        print("  (no CRITICAL or HIGH alerts found)")

    # ------------------------------------------------------------------
    # Save alert table
    # ------------------------------------------------------------------
    alert_cols = ["kw", "kwh", "ratio", "severity", "load_type", "day_name",
                  "week_status", "hour", "baseline_p95", "explanation"]
    save_cols = [c for c in alert_cols if c in alerts.columns]
    save_csv(alerts[save_cols].head(2000), STEEL_REPORTS_DIR, "peak_alerts.csv")

    # ------------------------------------------------------------------
    # Plot: demand timeline with severity colour coding
    # ------------------------------------------------------------------
    _plot_alerts(df, alerts, baseline_p95, thr_medium, thr_high, thr_critical)

    return alerts


def _plot_alerts(df, alerts, p95, thr_medium, thr_high, thr_critical):
    """Plot daily peak demand with alert severity bands."""
    daily_max = df["kw"].resample("D").max()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(daily_max.index, daily_max.values,
            color="#1565C0", linewidth=0.9, label="Daily peak demand (kW)")

    # Horizontal lines
    ax.axhline(p95,         color="gold",   linestyle="--", linewidth=1.2, label=f"P95 / LOW  = {p95:.0f} kW")
    ax.axhline(thr_medium,  color="orange", linestyle="--", linewidth=1.2, label=f"MEDIUM = {thr_medium:.0f} kW")
    ax.axhline(thr_high,    color="red",    linestyle="--", linewidth=1.2, label=f"HIGH   = {thr_high:.0f} kW")
    ax.axhline(thr_critical, color="darkred", linestyle="--", linewidth=1.5, label=f"CRITICAL = {thr_critical:.0f} kW")

    # Scatter critical/high daily peaks
    crit_days = alerts[alerts["severity"] == "CRITICAL"].resample("D")["kw"].max()
    high_days = alerts[alerts["severity"] == "HIGH"].resample("D")["kw"].max()
    if len(crit_days) > 0:
        ax.scatter(crit_days.index, crit_days.values, color="darkred", zorder=5, s=30, label="CRITICAL")
    if len(high_days) > 0:
        ax.scatter(high_days.index, high_days.values, color="red", zorder=5, s=20, label="HIGH")

    ax.set_title("Daily Peak Demand and Alert Thresholds")
    ax.set_ylabel("kW")
    ax.set_xlabel("Date")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(STEEL_FIGS_DIR, "12_peak_alerts.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    logger.info("Peak alert plot saved: %s", path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    alerts = run_peak_alerts()
    section("PEAK ALERT DETECTION COMPLETE")
    print(f"Alert table: {os.path.join(STEEL_REPORTS_DIR, 'peak_alerts.csv')}")
