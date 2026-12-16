"""
skab_eda.py  –  Exploratory Data Analysis for the SKAB dataset.

Run standalone:
    python src/skab_eda.py

Outputs
-------
reports/skab/
    skab_summary.csv
    skab_sensor_stats.csv
    skab_normal_vs_anomaly.csv

reports/figures/skab/
    01_sensor_overview.png
    02_anomaly_free_timeseries.png
    03_normal_vs_anomaly_boxplot.png
    04_correlation_heatmap.png
    05_anomaly_rate_by_subset.png
"""

import os
import logging

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import SKAB_REPORTS_DIR, SKAB_FIGS_DIR
from skab_data import load_all_skab, SENSOR_COLS, get_summary
from utils import get_logger, section, subsection, save_csv, ensure_dir

logger = get_logger(__name__)


def _save_fig(name: str) -> str:
    ensure_dir(SKAB_FIGS_DIR)
    path = os.path.join(SKAB_FIGS_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    logger.info("Figure saved: %s", path)
    return path


# ---------------------------------------------------------------------------
# EDA sections
# ---------------------------------------------------------------------------

def skab_overview(df: pd.DataFrame) -> None:
    """Print dataset overview."""
    section("1. SKAB DATASET OVERVIEW")
    summary = get_summary(df)
    print(summary.to_string(index=False))
    print(f"\nTotal rows    : {len(df):,}")
    print(f"Anomaly rows  : {int(df['anomaly'].sum()):,}  ({df['anomaly'].mean()*100:.2f}%)")
    print(f"Changepoints  : {int(df['changepoint'].sum()):,}")
    print(f"\nSubset counts:")
    print(df.groupby("subset").agg(rows=("anomaly", "size"),
                                    anomaly_pct=("anomaly", lambda x: f"{x.mean()*100:.2f}%")).to_string())
    return summary


def skab_sensor_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics for each sensor."""
    section("2. SENSOR ANALYSIS")

    normal  = df[df["anomaly"] == 0][SENSOR_COLS]
    anomaly = df[df["anomaly"] == 1][SENSOR_COLS]

    print("\nNormal readings – describe:")
    print(normal.describe().T.round(4).to_string())

    if len(anomaly) > 0:
        print("\nAnomalous readings – describe:")
        print(anomaly.describe().T.round(4).to_string())

    # Compare means
    comp = pd.DataFrame({
        "normal_mean":  normal.mean(),
        "anomaly_mean": anomaly.mean() if len(anomaly) > 0 else pd.Series(dtype=float),
        "normal_std":   normal.std(),
        "anomaly_std":  anomaly.std() if len(anomaly) > 0 else pd.Series(dtype=float),
    })
    comp["mean_diff_pct"] = (
        (comp["anomaly_mean"] - comp["normal_mean"]) / comp["normal_mean"].replace(0, np.nan) * 100
    )
    print("\nNormal vs Anomalous sensor means:")
    print(comp.round(4).to_string())

    return comp


def skab_timeseries_plot(df: pd.DataFrame) -> None:
    """Plot all sensors for the anomaly-free file."""
    section("3. ANOMALY-FREE TIME SERIES")

    af = df[df["subset"] == "anomaly-free"]
    if len(af) == 0:
        logger.warning("No anomaly-free data found.")
        return

    fig, axes = plt.subplots(len(SENSOR_COLS), 1, figsize=(14, 2.2 * len(SENSOR_COLS)),
                              sharex=True)
    for ax, col in zip(axes, SENSOR_COLS):
        ax.plot(af.index, af[col], linewidth=0.6, color="#1565C0")
        ax.set_ylabel(col, fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_title("SKAB Anomaly-Free: All Sensors")
    _save_fig("02_anomaly_free_timeseries.png")


def skab_normal_vs_anomaly_plot(df: pd.DataFrame) -> None:
    """Box plots comparing normal vs anomalous sensor distributions."""
    section("4. NORMAL vs ANOMALOUS SENSOR DISTRIBUTIONS")

    normal  = df[df["anomaly"] == 0][SENSOR_COLS]
    anomaly = df[df["anomaly"] == 1][SENSOR_COLS]

    if len(anomaly) == 0:
        logger.info("No anomalous data to compare.")
        return

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    axes = axes.flatten()

    for ax, col in zip(axes, SENSOR_COLS):
        ax.boxplot(
            [normal[col].dropna().values, anomaly[col].dropna().values],
            tick_labels=["Normal", "Anomaly"],
            patch_artist=True,
            boxprops=dict(facecolor="#90CAF9"),
            medianprops=dict(color="navy", linewidth=2),
        )
        ax.set_title(col, fontsize=9)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)

    fig.suptitle("SKAB: Normal vs Anomalous – Sensor Distributions", fontsize=12)
    _save_fig("03_normal_vs_anomaly_boxplot.png")


def skab_sensor_overview_plot(df: pd.DataFrame) -> None:
    """Multi-panel sensor overview for a sample anomaly file."""
    section("5. SENSOR OVERVIEW (valve1/0)")

    sample = df[(df["subset"] == "valve1") & (df["file_id"] == "0")]
    if len(sample) == 0:
        logger.warning("valve1/0 not found in combined DataFrame, skipping plot.")
        return

    fig, axes = plt.subplots(len(SENSOR_COLS) + 1, 1,
                              figsize=(14, 2.0 * (len(SENSOR_COLS) + 1)), sharex=True)
    colors = ["#1565C0", "#00897B", "#F57C00", "#8E24AA",
              "#D81B60", "#039BE5", "#43A047", "#FB8C00"]

    for ax, col, color in zip(axes[:-1], SENSOR_COLS, colors):
        ax.plot(sample.index, sample[col], linewidth=0.6, color=color)
        ax.set_ylabel(col, fontsize=8)
        ax.grid(alpha=0.3)
        # shade anomaly regions
        anom_idx = sample[sample["anomaly"] == 1].index
        if len(anom_idx) > 0:
            ax.axvspan(anom_idx[0], anom_idx[-1], alpha=0.1, color="red")

    # bottom panel: anomaly label
    axes[-1].fill_between(sample.index, sample["anomaly"].values,
                           step="mid", alpha=0.7, color="red", label="anomaly")
    axes[-1].set_ylabel("anomaly", fontsize=8)
    axes[-1].set_ylim(-0.1, 1.5)
    axes[-1].legend(fontsize=8)
    axes[0].set_title("SKAB valve1/0 – All Sensors and Anomaly Label")
    _save_fig("01_sensor_overview.png")


def skab_correlation_plot(df: pd.DataFrame) -> None:
    """Sensor correlation heatmap using normal data only."""
    normal = df[df["anomaly"] == 0][SENSOR_COLS]
    corr   = normal.corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(len(SENSOR_COLS)))
    ax.set_yticks(range(len(SENSOR_COLS)))
    ax.set_xticklabels(SENSOR_COLS, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(SENSOR_COLS, fontsize=9)
    plt.colorbar(im, ax=ax)
    ax.set_title("SKAB Sensor Correlation (Normal data)")
    for i in range(len(SENSOR_COLS)):
        for j in range(len(SENSOR_COLS)):
            ax.text(j, i, f"{corr.values[i,j]:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if abs(corr.values[i, j]) > 0.6 else "black")
    _save_fig("04_correlation_heatmap.png")


def skab_anomaly_rate_plot(df: pd.DataFrame) -> None:
    """Bar chart of anomaly rate per subset."""
    rates = df.groupby("subset")["anomaly"].mean() * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(rates.index, rates.values, color="#1565C0", edgecolor="white")
    ax.set_ylabel("Anomaly Rate (%)")
    ax.set_title("SKAB Anomaly Rate by Subset")
    ax.grid(axis="y", alpha=0.3)
    for i, (subset, rate) in enumerate(rates.items()):
        ax.text(i, rate + 0.5, f"{rate:.1f}%", ha="center", fontsize=9)
    _save_fig("05_anomaly_rate_by_subset.png")


# ---------------------------------------------------------------------------
# Main EDA runner
# ---------------------------------------------------------------------------

def run_eda() -> dict:
    ensure_dir(SKAB_REPORTS_DIR)
    ensure_dir(SKAB_FIGS_DIR)

    section("SKAB EDA  –  NEXORA SYNAPSE Phase 1")

    df = load_all_skab()

    summary    = skab_overview(df)
    sensor_comp = skab_sensor_analysis(df)
    skab_timeseries_plot(df)
    skab_normal_vs_anomaly_plot(df)
    skab_sensor_overview_plot(df)
    skab_correlation_plot(df)
    skab_anomaly_rate_plot(df)

    save_csv(summary,     SKAB_REPORTS_DIR, "skab_summary.csv")
    save_csv(sensor_comp, SKAB_REPORTS_DIR, "skab_normal_vs_anomaly.csv")

    return {"df": df, "summary": summary, "sensor_comp": sensor_comp}


if __name__ == "__main__":
    run_eda()
    section("SKAB EDA COMPLETE")
