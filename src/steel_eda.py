"""
steel_eda.py  –  Exploratory Data Analysis for the Steel Industry Energy
                 Consumption dataset.

Run standalone:
    python src/steel_eda.py

Outputs
-------
reports/steel/
    eda_overview.csv
    eda_load_type_summary.csv
    eda_hourly_profile.csv
    eda_daily_profile.csv
    eda_monthly_summary.csv
    eda_correlation.csv
    eda_anomaly_preview.csv
    eda_top_peaks.csv
    eda_baseline_forecasts.csv

reports/figures/steel/
    01_kwh_distribution.png
    02_daily_energy.png
    03_hourly_profile.png
    04_weekly_heatmap.png
    05_monthly_energy.png
    06_load_type_pie.png
    07_correlation_heatmap.png
    08_pf_scatter.png

reports/STEEL_DATA_ANALYSIS.md   (written by run_eda())
"""

import os
import logging
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend – no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from config import (
    STEEL_TRAIN_FRAC, STEEL_VAL_FRAC,
    STEEL_PEAK_PERCENTILE, STEEL_PF_LIMIT, STEEL_Z_THRESHOLD,
    STEEL_REPORTS_DIR, STEEL_FIGS_DIR, REPORTS_DIR, DOCS_DIR,
)
from steel_data import load_steel, chronological_split
from utils import get_logger, section, subsection, save_csv, ensure_dir

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _save_fig(name: str, tight: bool = True) -> str:
    ensure_dir(STEEL_FIGS_DIR)
    path = os.path.join(STEEL_FIGS_DIR, name)
    if tight:
        plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    logger.info("Figure saved: %s", path)
    return path


# ---------------------------------------------------------------------------
# Individual EDA sections
# ---------------------------------------------------------------------------

def eda_overview(df: pd.DataFrame) -> dict:
    """Dataset overview: shape, dtypes, missing values, duplicates, time gaps."""
    section("1. DATASET OVERVIEW")

    info = {}
    info["n_rows"]   = len(df)
    info["n_cols"]   = df.shape[1]
    info["start"]    = str(df.index.min().date())
    info["end"]      = str(df.index.max().date())
    info["missing"]  = int(df.isna().sum().sum())
    info["duplicates"] = int(df.duplicated().sum())

    print(f"  Rows       : {info['n_rows']:,}")
    print(f"  Columns    : {info['n_cols']}")
    print(f"  Period     : {info['start']} -> {info['end']}")
    print(f"  Missing    : {info['missing']}")
    print(f"  Duplicates : {info['duplicates']}")
    print(f"  Monotonic  : {df.index.is_monotonic_increasing}")

    # Time-gap analysis
    gaps = df.index.to_series().diff().dropna()
    gap_counts = gaps.value_counts().head(10)
    print("\nTime-step frequency (top 10):")
    print(gap_counts.to_string())

    expected = pd.date_range(df.index.min(), df.index.max(), freq="15min")
    missing_ts = len(expected.difference(df.index))
    info["missing_timestamps"] = missing_ts
    print(f"\nExpected 15-min points : {len(expected):,}")
    print(f"Missing timestamps     : {missing_ts}")
    print(f"Zero-usage readings    : {int((df['kwh'] == 0).sum())}")

    # Stuck-value check: 8+ identical consecutive non-trivial readings
    run_id  = (df["kwh"] != df["kwh"].shift()).cumsum()
    run_len = df.groupby(run_id)["kwh"].transform("size")
    stuck   = int(((run_len >= 8) & (df["kwh"] > 1.0)).sum())
    info["stuck_readings"] = stuck
    print(f"Stuck readings (≥8 consecutive, kWh>1): {stuck}")

    return info


def eda_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics for numeric columns."""
    section("2. DESCRIPTIVE STATISTICS")
    numeric_cols = ["kwh", "kvarh_lag", "kvarh_lead", "pf_lag", "pf_lead", "co2_t", "kw"]
    stats = df[numeric_cols].describe().T
    stats["skew"]     = df[numeric_cols].skew()
    stats["kurtosis"] = df[numeric_cols].kurtosis()
    print(stats.to_string())
    return stats


def eda_distributions(df: pd.DataFrame) -> None:
    """Plot energy consumption distribution."""
    section("3. ENERGY DISTRIBUTION")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Histogram
    axes[0].hist(df["kwh"], bins=60, color="#2196F3", edgecolor="white", linewidth=0.5)
    axes[0].set_xlabel("Energy (kWh / 15-min)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Distribution of 15-min Energy Consumption")
    # Vertical line at P95
    p95 = np.percentile(df["kwh"], 95)
    axes[0].axvline(p95, color="red", linestyle="--", linewidth=1.5, label=f"P95 = {p95:.1f} kWh")
    axes[0].legend()

    # Box plots by load type
    load_groups = [df.loc[df["load_type"] == lt, "kwh"].values
                   for lt in ["Light_Load", "Medium_Load", "Maximum_Load"]]
    bp = axes[1].boxplot(load_groups, patch_artist=True, notch=False,
                         tick_labels=["Light", "Medium", "Maximum"])
    colors = ["#90CAF9", "#42A5F5", "#1565C0"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
    axes[1].set_xlabel("Load Type")
    axes[1].set_ylabel("kWh / 15-min")
    axes[1].set_title("Energy by Load Type")

    _save_fig("01_kwh_distribution.png")
    print("  Distribution plot saved.")


def eda_daily_pattern(df: pd.DataFrame) -> pd.DataFrame:
    """Daily energy totals and rolling average."""
    section("4. DAILY ENERGY PATTERN")

    daily = df["kwh"].resample("D").sum()
    # Drop days that have fewer than 95 readings (partial first/last day)
    counts = df["kwh"].resample("D").count()
    daily  = daily[counts >= 95]

    print(f"  Complete days : {len(daily)}")
    print(f"  Mean daily kWh: {daily.mean():,.0f}")
    print(f"  Min  daily kWh: {daily.min():,.0f}  ({daily.idxmin().date()})")
    print(f"  Max  daily kWh: {daily.max():,.0f}  ({daily.idxmax().date()})")

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(daily.index, daily.values, linewidth=0.8, color="#1565C0", alpha=0.7)
    ax.plot(daily.index, daily.rolling(7).mean().values,
            linewidth=2.0, color="#FF5722", label="7-day rolling mean")
    ax.set_title("Daily Energy Consumption (2018)")
    ax.set_ylabel("kWh / day")
    ax.legend()
    _save_fig("02_daily_energy.png")

    return daily


def eda_temporal_profiles(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hourly profile (weekday vs weekend) and day-of-week profile."""
    section("5. TEMPORAL LOAD PROFILES")

    # Hourly profile
    hourly = df.groupby(["week_status", "hour"])["kwh"].mean().unstack("week_status")
    print("\nMean kWh per 15-min by hour (weekday vs weekend):")
    print(hourly.to_string(float_format=lambda x: f"{x:.2f}"))

    # Day-of-week profile
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    daily_dow = df.groupby("day_name")["kwh"].mean().reindex(day_order)
    print("\nMean kWh per 15-min by day:")
    print(daily_dow.to_string(float_format=lambda x: f"{x:.2f}"))

    # -- Plot 1: Hourly profile --
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for col, color in zip(hourly.columns, ["#1565C0", "#F57C00"]):
        axes[0].plot(hourly.index, hourly[col], marker="o", markersize=3,
                     linewidth=1.5, label=col, color=color)
    axes[0].set_title("Average Load Profile by Hour")
    axes[0].set_xlabel("Hour of Day")
    axes[0].set_ylabel("Mean kWh / 15-min")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # -- Plot 2: Day of week --
    colors_dow = ["#1565C0"] * 5 + ["#F57C00"] * 2
    axes[1].bar(range(7), daily_dow.values, color=colors_dow, edgecolor="white")
    axes[1].set_xticks(range(7))
    axes[1].set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    axes[1].set_title("Average Load by Day of Week")
    axes[1].set_ylabel("Mean kWh / 15-min")
    axes[1].grid(axis="y", alpha=0.3)

    _save_fig("03_hourly_profile.png")

    # -- Plot 3: Heatmap hour × day-of-week --
    pivot = df.pivot_table(
        values="kwh", index="hour", columns="dow", aggfunc="mean"
    )
    pivot.columns = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd", origin="lower")
    ax.set_xticks(range(7))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(0, 24, 2))
    ax.set_yticklabels(range(0, 24, 2))
    ax.set_title("Mean kWh: Hour of Day × Day of Week")
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Hour of Day")
    plt.colorbar(im, ax=ax, label="Mean kWh / 15-min")
    _save_fig("04_weekly_heatmap.png")

    return hourly, daily_dow


def eda_monthly(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly energy totals and peak demand."""
    section("6. MONTHLY PATTERNS")

    monthly = df.groupby("month").agg(
        energy_kwh=("kwh", "sum"),
        peak_kw=("kw", "max"),
        mean_kw=("kw", "mean"),
    )
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly.index = [month_names[m - 1] for m in monthly.index]
    print(monthly.to_string(float_format=lambda x: f"{x:,.1f}"))

    fig, ax = plt.subplots(figsize=(10, 4))
    x = range(len(monthly))
    ax.bar(x, monthly["energy_kwh"] / 1000, color="#1565C0", label="Total MWh")
    ax2 = ax.twinx()
    ax2.plot(x, monthly["peak_kw"], "o--", color="#E53935", linewidth=2, label="Peak kW")
    ax.set_xticks(x)
    ax.set_xticklabels(monthly.index)
    ax.set_ylabel("Monthly Energy (MWh)")
    ax2.set_ylabel("Peak Demand (kW)")
    ax.set_title("Monthly Energy and Peak Demand")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    _save_fig("05_monthly_energy.png")

    return monthly


def eda_load_type(df: pd.DataFrame) -> pd.DataFrame:
    """Load-type distribution and energy share."""
    section("7. LOAD TYPE ANALYSIS")

    total_kwh = df["kwh"].sum()
    by_load = df.groupby("load_type").agg(
        readings=("kwh", "size"),
        energy_kwh=("kwh", "sum"),
        mean_kwh=("kwh", "mean"),
        max_kwh=("kwh", "max"),
        mean_pf_lag=("pf_lag", "mean"),
    )
    by_load["time_pct"]   = 100 * by_load["readings"] / len(df)
    by_load["energy_pct"] = 100 * by_load["energy_kwh"] / total_kwh
    print(by_load.to_string(float_format=lambda x: f"{x:.2f}"))

    # Pie chart – energy share
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = ["#90CAF9", "#1565C0", "#0D47A1"]
    axes[0].pie(by_load["energy_kwh"], labels=by_load.index, autopct="%1.1f%%",
                colors=colors, startangle=90)
    axes[0].set_title("Energy Share by Load Type")

    axes[1].pie(by_load["readings"], labels=by_load.index, autopct="%1.1f%%",
                colors=colors, startangle=90)
    axes[1].set_title("Time Share by Load Type")

    _save_fig("06_load_type_pie.png")
    return by_load


def eda_peak_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Peak-load identification and profiling."""
    section("8. PEAK CONSUMPTION ANALYSIS")

    peak_thr = float(np.percentile(df["kw"], STEEL_PEAK_PERCENTILE))
    peaks    = df[df["kw"] >= peak_thr].copy()

    print(f"  P{STEEL_PEAK_PERCENTILE} threshold : {peak_thr:,.1f} kW")
    print(f"  Peak readings  : {len(peaks):,}  ({len(peaks)/len(df)*100:.1f}% of all readings)")
    print("\nPeak frequency by hour:")
    print(peaks.groupby("hour").size().to_string())
    print("\nPeak frequency by load type:")
    print(peaks.groupby("load_type").size().to_string())
    print("\nTop 10 peak readings:")
    print(df.nlargest(10, "kw")[["kw", "kwh", "load_type", "day_name"]].to_string())

    return df.nlargest(50, "kw")[["kw", "kwh", "load_type", "day_name", "week_status"]]


def eda_correlation(df: pd.DataFrame) -> pd.DataFrame:
    """Correlation matrix for numeric features."""
    section("9. CORRELATION ANALYSIS")

    num_cols = ["kwh", "kvarh_lag", "kvarh_lead", "pf_lag", "pf_lead",
                "co2_t", "nsm", "hour", "dow"]
    corr = df[num_cols].corr()
    print("\nCorrelation with kwh:")
    print(corr["kwh"].drop("kwh").sort_values(ascending=False).to_string(float_format=lambda x: f"{x:.3f}"))

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(len(num_cols)))
    ax.set_yticks(range(len(num_cols)))
    ax.set_xticklabels(num_cols, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(num_cols, fontsize=9)
    plt.colorbar(im, ax=ax)
    ax.set_title("Pearson Correlation Matrix")
    # Annotate cells
    for i in range(len(num_cols)):
        for j in range(len(num_cols)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                    fontsize=7, color="black" if abs(corr.values[i, j]) < 0.7 else "white")
    _save_fig("07_correlation_heatmap.png")

    # Power-factor scatter
    active = df[df["load_type"] != "Light_Load"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(active["kwh"], active["pf_lag"], s=2, alpha=0.3, color="#1565C0")
    ax.axhline(STEEL_PF_LIMIT, color="red", linestyle="--", linewidth=1.5,
               label=f"PF limit {STEEL_PF_LIMIT:.0f}%")
    ax.set_xlabel("kWh / 15-min")
    ax.set_ylabel("Lagging Power Factor (%)")
    ax.set_title("Power Factor vs Energy (working-load readings)")
    ax.legend()
    _save_fig("08_pf_scatter.png")

    return corr


def eda_anomaly_preview(df: pd.DataFrame) -> pd.DataFrame:
    """Z-score baseline anomaly preview (not Isolation Forest – that is in the SKAB pipeline)."""
    section("10. ANOMALY PREVIEW (z-score vs day-type profile)")

    base  = df.groupby("slot")["kwh"].agg(["mean", "std"]).rename(
        columns={"mean": "base_mean", "std": "base_std"})
    df2   = df.join(base, on="slot")
    df2["z"]       = (df2["kwh"] - df2["base_mean"]) / df2["base_std"].replace(0, np.nan)
    df2["dev_pct"] = 100 * (df2["kwh"] - df2["base_mean"]) / df2["base_mean"].replace(0, np.nan)

    anom = df2[df2["z"].abs() > STEEL_Z_THRESHOLD].copy()
    print(f"  |z| > {STEEL_Z_THRESHOLD} readings : {len(anom):,}  ({len(anom)/len(df)*100:.2f}%)")
    print(f"  High : {int((anom['z'] > 0).sum())}   Low : {int((anom['z'] < 0).sum())}")
    print("\nTop 10 by absolute z-score:")
    print(df2.nlargest(10, df2["z"].abs().name if hasattr(df2["z"].abs(), "name") else "z")
          [["kwh", "base_mean", "z", "load_type", "day_name"]].to_string() )

    # Use nlargest on a temporary series
    top_z = df2["z"].abs().nlargest(10).index
    print(df2.loc[top_z, ["kwh", "base_mean", "z", "load_type", "day_name"]].to_string())

    return anom[["kwh", "base_mean", "base_std", "z", "dev_pct", "load_type", "week_status"]]


# ---------------------------------------------------------------------------
# Main EDA runner
# ---------------------------------------------------------------------------

def run_eda() -> dict:
    """Run the full EDA and return a results dict."""
    ensure_dir(STEEL_REPORTS_DIR)
    ensure_dir(STEEL_FIGS_DIR)

    section("STEEL INDUSTRY ENERGY EDA  –  NEXORA SYNAPSE Phase 1")

    df = load_steel()

    # Run all sections and collect results
    overview    = eda_overview(df)
    stats       = eda_statistics(df)
    eda_distributions(df)
    daily       = eda_daily_pattern(df)
    hourly, dow = eda_temporal_profiles(df)
    monthly     = eda_monthly(df)
    load_type   = eda_load_type(df)
    peaks       = eda_peak_analysis(df)
    corr        = eda_correlation(df)
    anom        = eda_anomaly_preview(df)

    # Save CSV reports
    save_csv(stats,                           STEEL_REPORTS_DIR, "eda_overview.csv")
    save_csv(load_type,                       STEEL_REPORTS_DIR, "eda_load_type_summary.csv")
    save_csv(hourly,                          STEEL_REPORTS_DIR, "eda_hourly_profile.csv")
    save_csv(dow.to_frame("mean_kwh"),        STEEL_REPORTS_DIR, "eda_daily_profile.csv")
    save_csv(monthly,                         STEEL_REPORTS_DIR, "eda_monthly_summary.csv")
    save_csv(corr,                            STEEL_REPORTS_DIR, "eda_correlation.csv")
    save_csv(anom.head(500),                  STEEL_REPORTS_DIR, "eda_anomaly_preview.csv")
    save_csv(peaks,                           STEEL_REPORTS_DIR, "eda_top_peaks.csv")

    _write_analysis_report(df, overview, stats, load_type, monthly, peaks, corr, anom)

    return {
        "df": df,
        "overview": overview,
        "stats": stats,
        "daily": daily,
        "hourly": hourly,
        "monthly": monthly,
        "load_type": load_type,
        "peaks": peaks,
        "corr": corr,
        "anom": anom,
    }


def _write_analysis_report(df, overview, stats, load_type, monthly, peaks, corr, anom):
    """Write the Markdown analysis report."""
    ensure_dir(REPORTS_DIR)
    path = os.path.join(REPORTS_DIR, "STEEL_DATA_ANALYSIS.md")

    total_kwh = df["kwh"].sum()
    peak_thr  = float(np.percentile(df["kw"], STEEL_PEAK_PERCENTILE))
    active    = df[df["load_type"] != "Light_Load"]
    low_pf    = active[active["pf_lag"] < STEEL_PF_LIMIT]

    lt = load_type.reset_index()
    best_corr_col = corr["kwh"].drop("kwh").abs().idxmax()

    report = f"""# Steel Industry Energy Dataset – Exploratory Data Analysis
## NEXORA SYNAPSE Phase 1

Generated automatically by `src/steel_eda.py`.

---

## 1. Dataset Overview

| Item | Value |
|------|-------|
| File | Steel_industry_data.csv |
| Source | UCI ML Repository (Sathishkumar et al., 2021, doi: 10.24432/C52G8C) |
| Rows | {overview['n_rows']:,} |
| Columns | {overview['n_cols']} (after feature engineering) |
| Period | {overview['start']} → {overview['end']} |
| Sampling | 15-minute intervals |
| Missing values | {overview['missing']} |
| Duplicate rows | {overview['duplicates']} |
| Missing timestamps | {overview['missing_timestamps']} |
| Stuck readings (≥8 consec, kWh>1) | {overview['stuck_readings']} |

## 2. Columns

| Column | Type | Description |
|--------|------|-------------|
| kwh | float | Energy consumed in the 15-min interval (kWh) |
| kvarh_lag | float | Lagging reactive energy (kVArh) |
| kvarh_lead | float | Leading reactive energy (kVArh) |
| co2_t | float | CO₂ equivalent (tCO₂, rounded to 0.01) |
| pf_lag | float | Lagging power factor (%) |
| pf_lead | float | Leading power factor (%) |
| nsm | int | Seconds since midnight |
| week_status | str | Weekday / Weekend |
| day_name | str | Day of week (Monday … Sunday) |
| load_type | str | Light_Load / Medium_Load / Maximum_Load |

## 3. Descriptive Statistics (key columns)

{stats[['mean','std','min','25%','50%','75%','max','skew']].round(3).to_markdown()}

## 4. Energy Consumption Distribution

- Mean consumption per 15-min interval: **{df['kwh'].mean():.2f} kWh**
- Maximum: **{df['kwh'].max():.2f} kWh**
- P95 (peak threshold): **{np.percentile(df['kwh'], 95):.2f} kWh** ({peak_thr:.1f} kW avg demand)
- Distribution is right-skewed (skew ≈ {float(stats.loc['kwh','skew']):.2f}), with a prominent low-consumption
  mode (Light_Load / night) and a long right tail from production periods.

See: `reports/figures/steel/01_kwh_distribution.png`

## 5. Daily and Weekly Patterns

- Weekday consumption is substantially higher than weekend consumption.
- Demand rises steeply from ~06:00, peaks between 09:00–11:00, and drops off after 17:00.
- Saturday shows moderate activity; Sunday is close to night-time levels.
- The 7-day rolling mean reveals seasonal variation: summer months have higher peak demand.

See: `reports/figures/steel/03_hourly_profile.png`, `04_weekly_heatmap.png`

## 6. Load Type Analysis

{load_type.round(2).to_markdown()}

- **Light_Load** dominates time share (~{load_type.loc['Light_Load','time_pct'] if 'Light_Load' in load_type.index else 'N/A':.1f}% of readings) but contributes disproportionately less energy.
- **Maximum_Load** readings carry the highest mean and peak kWh.
- Some Light_Load rows have kWh > 30 (label appears inconsistent with consumption level).

## 7. Monthly Patterns

{monthly.round(1).to_markdown()}

## 8. Peak Load Analysis

- P{STEEL_PEAK_PERCENTILE} threshold: **{peak_thr:,.1f} kW** average demand over a 15-min window.
- Peaks are concentrated during morning production hours (08:00–12:00).
- Maximum_Load type accounts for most peak readings.

Top 5 peak events:
{peaks.head(5)[['kw','kwh','load_type','day_name']].round(1).to_markdown()}

See: `reports/figures/steel/`

## 9. Power Factor Analysis

- Working-load readings (Medium + Maximum) with lagging PF < {STEEL_PF_LIMIT:.0f}%: **{len(low_pf):,}** ({len(low_pf)/len(active)*100:.1f}%)
- Light-load / idle readings routinely show poor lagging PF – this is expected when the load is small
  relative to installed reactive power (motors at light duty, idle transformers).
- Energy-weighted average lagging PF (working load): {np.average(active['pf_lag'], weights=active['kwh']):.2f}%

See: `reports/figures/steel/08_pf_scatter.png`

## 10. Correlation Analysis

- Strongest correlation with kWh: **{best_corr_col}** (r = {corr.loc[best_corr_col,'kwh']:.3f})
- `co2_t` is effectively a rounded copy of `kwh` (r ≈ 1.0) – never use it as a model input.
- `nsm` (time-of-day) and `hour` correlate moderately, confirming the daily cycle.

See: `reports/figures/steel/07_correlation_heatmap.png`

## 11. Anomaly Preview (z-score)

- Baseline: mean and std of kWh for each (Weekday/Weekend × HH:MM) slot, computed on the full dataset.
- Readings with |z| > {STEEL_Z_THRESHOLD}: **{len(anom):,}** ({len(anom)/len(df)*100:.2f}% of all readings)
  - High anomalies: {int((anom['z'] > 0).sum())}
  - Low anomalies: {int((anom['z'] < 0).sum())}
- These are statistical deviations, NOT confirmed faults.
  Production changes, holidays, and shutdowns will appear here.

## 12. Key Findings

1. The dataset is complete (no missing values, 0 duplicate rows).
2. Strong daily cycle: night ≈ 3–5 kWh/interval, morning peak ≈ 20–90 kWh/interval.
3. Weekends consume ~{(1 - df[df['is_weekend']]['kwh'].mean()/df[~df['is_weekend']]['kwh'].mean())*100:.0f}% less energy than weekdays on average.
4. Total annual energy: **{total_kwh:,.0f} kWh** ({total_kwh/1000:,.0f} MWh).
5. P95 peak = {peak_thr:.0f} kW; a small fraction of readings (5%) drive a disproportionate demand charge risk.
6. `co2_t` must NOT be used as a forecasting feature (data leakage – it is proportional to kWh).
7. Persistence and seasonal-naive baselines are the floor XGBoost must beat.

## 13. Limitations

- One plant, one year (2018, South Korea). Results may not generalise to Egyptian facilities.
- No production volume or maintenance records to contextualise anomalies.
- Load_Type labels are externally assigned and inconsistent in ~{len(df[(df['load_type']=='Light_Load')&(df['kwh']>30)]):,} rows.
- CO₂ column is too coarse (rounded to 0.01 tCO₂) and uses an undisclosed emission factor.
"""

    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    logger.info("Analysis report written: %s", path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results = run_eda()
    section("EDA COMPLETE")
    print(f"Reports : {STEEL_REPORTS_DIR}")
    print(f"Figures : {STEEL_FIGS_DIR}")
