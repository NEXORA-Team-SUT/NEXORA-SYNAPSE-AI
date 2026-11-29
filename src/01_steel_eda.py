"""
NEXORA | SYNAPSE - Steel Industry Energy Dataset: Exploration & Decision Support
Uses only numpy + pandas.

Run:
    python src/01_steel_eda.py        (run from the project root)

What it does:
    1. Load + clean (fixes the midnight timestamp issue)
    2. Data-quality report (the same checks SYNAPSE will do on live sensor data)
    3. Energy KPIs, load profiles (hour / day / month / load type)
    4. Peak-load analysis (for peak alerts)
    5. Power-factor analysis
    6. Cost and CO2 (configurable tariff - NOT a real Egyptian tariff)
    7. Baseline profile + simple anomaly preview (z-score)
    8. Naive forecasting baselines (MAE / RMSE) that XGBoost must beat
    9. Decision summary + saves CSV tables in ./analysis_output
"""

import os
import sys
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# CONFIG - change these
# ----------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "raw", "energy_steel", "Steel_industry_data.csv")
if len(sys.argv) > 1:
    DATA_PATH = sys.argv[1]

# PLACEHOLDER tariff. Replace with the confirmed EgyptERA tariff for the
# facility's customer category (proposal section 6.7). Result is in "currency units".
TARIFF_PER_KWH = 1.0

PEAK_PERCENTILE = 95        # peak-alert threshold = this percentile of 15-min kW demand
PF_LIMIT = 90.0             # power factor (%) threshold used for the low-PF check (configurable)
Z_THRESHOLD = 3.0           # anomaly preview threshold
TEST_FRACTION = 0.20        # chronological test split (last 20% of the year)
INTERVAL_HOURS = 0.25       # data is every 15 minutes

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")

OUT_DIR = os.path.join(ROOT, "reports", "steel_eda")
os.makedirs(OUT_DIR, exist_ok=True)


def title(text):
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)


def save(df, name):
    path = os.path.join(OUT_DIR, name)
    df.to_csv(path)
    print(f"   [saved] {path}")


# ----------------------------------------------------------------------------
# 1. LOAD + CLEAN
# ----------------------------------------------------------------------------
title("1. LOAD & CLEAN")
raw = pd.read_csv(DATA_PATH)
print(f"Rows: {raw.shape[0]:,} | Columns: {raw.shape[1]}")

# Shorter, code-friendly column names
df = raw.rename(columns={
    "Usage_kWh": "kwh",
    "Lagging_Current_Reactive.Power_kVarh": "kvarh_lag",
    "Leading_Current_Reactive_Power_kVarh": "kvarh_lead",
    "CO2(tCO2)": "co2_t",
    "Lagging_Current_Power_Factor": "pf_lag",
    "Leading_Current_Power_Factor": "pf_lead",
    "NSM": "nsm",
    "WeekStatus": "week_status",
    "Day_of_week": "day_name",
    "Load_Type": "load_type",
}).copy()

df["timestamp"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")

# Known quirk: the 00:00 reading (NSM == 0) is the END of the last interval of the day,
# but it carries the SAME date as the day before it. Move it to the next day.
midnight_rows = int((df["nsm"] == 0).sum())
df.loc[df["nsm"] == 0, "timestamp"] += pd.Timedelta(days=1)
df = df.sort_values("timestamp").set_index("timestamp").drop(columns=["date"])
print(f"Midnight rows shifted to next day: {midnight_rows}")
print(f"Period: {df.index.min()}  ->  {df.index.max()}")
print(f"Timestamps strictly increasing after fix: {df.index.is_monotonic_increasing}")

# Helper features
df["hour"] = df.index.hour
df["month"] = df.index.month
df["dow"] = df.index.dayofweek                 # 0 = Monday
df["kw"] = df["kwh"] / INTERVAL_HOURS          # average demand over the 15-min window
df["kvar_lag"] = df["kvarh_lag"] / INTERVAL_HOURS
# shift hour so the 00:00 reading counts with the previous day's last interval is not needed here

# ----------------------------------------------------------------------------
# 2. DATA QUALITY (same ideas as SYNAPSE sensor diagnostics)
# ----------------------------------------------------------------------------
title("2. DATA QUALITY REPORT")
print("Missing values per column:")
print(df.isna().sum().to_string())
print(f"\nDuplicated rows: {df.duplicated().sum()}")

gaps = df.index.to_series().diff().dropna()
print(f"Time step counts:\n{gaps.value_counts().to_string()}")
expected = pd.date_range(df.index.min(), df.index.max(), freq="15min")
print(f"Expected 15-min points: {len(expected):,} | Missing timestamps: {len(expected.difference(df.index))}")

print(f"\nZero-usage readings: {(df['kwh'] == 0).sum()}")

# Stuck / flatline check: same kWh for 8 consecutive readings (2 hours) while load is NOT near zero
run_id = (df["kwh"] != df["kwh"].shift()).cumsum()
run_len = df.groupby(run_id)["kwh"].transform("size")
stuck = (run_len >= 8) & (df["kwh"] > 1.0)
print(f"Potentially stuck readings (>=8 identical consecutive, kWh > 1): {int(stuck.sum())}")

# Physical consistency: PF should equal kWh / sqrt(kWh^2 + kVArh^2)
pf_calc = 100 * df["kwh"] / np.sqrt(df["kwh"] ** 2 + df["kvarh_lag"] ** 2)
mask = (df["kwh"] > 0) & (df["kvarh_lead"] == 0)
err = (pf_calc[mask] - df.loc[mask, "pf_lag"]).abs()
print(f"Lagging PF recomputed from kWh & kVArh vs reported PF -> mean abs diff: {err.mean():.3f} points, "
      f"readings with diff > 2 points: {(err > 2).sum()} of {mask.sum():,}")

# Label consistency: Light_Load rows that consume a lot of energy
odd = df[(df["load_type"] == "Light_Load") & (df["kwh"] > 30)]
print(f"Light_Load readings with kWh > 30: {len(odd)} (label looks inconsistent with consumption)")
print(f"   dates affected (top 5 by count): {odd.groupby(odd.index.date).size().nlargest(5).to_dict()}")

# Range / plausibility
print("\nRanges (min / max):")
print(df[["kwh", "kvarh_lag", "kvarh_lead", "pf_lag", "pf_lead", "co2_t"]].agg(["min", "max"]).T.to_string())

# CO2 resolution warning
print(f"\nCO2 column unique values: {df['co2_t'].nunique()} (rounded to 0.01 tCO2 -> very coarse resolution)")

# ----------------------------------------------------------------------------
# 3. ENERGY KPIs + PROFILES
# ----------------------------------------------------------------------------
title("3. ENERGY KPIs & LOAD PROFILES")
total_kwh = df["kwh"].sum()
print(f"Total energy: {total_kwh:,.0f} kWh  ({total_kwh / 1000:,.1f} MWh)")
print(f"Average demand: {df['kw'].mean():,.1f} kW | Peak demand (15-min avg): {df['kw'].max():,.1f} kW")
print(f"Load factor (avg/peak): {df['kw'].mean() / df['kw'].max():.2%}")
daily = df["kwh"].resample("D").sum()
daily = daily[df["kwh"].resample("D").count() >= 95]       # drop the partial first/last day
print(f"Daily energy: mean {daily.mean():,.0f} | min {daily.min():,.0f} ({daily.idxmin().date()}) "
      f"| max {daily.max():,.0f} ({daily.idxmax().date()}) kWh")

by_load = df.groupby("load_type").agg(
    readings=("kwh", "size"),
    share_of_time=("kwh", lambda s: len(s) / len(df)),
    energy_kwh=("kwh", "sum"),
    mean_kwh=("kwh", "mean"),
    mean_pf_lag=("pf_lag", "mean"),
)
by_load["share_of_energy"] = by_load["energy_kwh"] / total_kwh
print("\nBy Load_Type:")
print(by_load.to_string())

hourly = df.groupby(["week_status", "hour"])["kwh"].mean().unstack(0)
print("\nAverage kWh per 15 min by hour (weekday vs weekend):")
print(hourly.to_string())

by_day = df.groupby("day_name")["kwh"].mean().reindex(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
print("\nAverage kWh per 15 min by day of week:")
print(by_day.to_string())

monthly = df.groupby("month").agg(energy_kwh=("kwh", "sum"), peak_kw=("kw", "max"))
print("\nMonthly energy & peak demand:")
print(monthly.to_string())

save(hourly, "profile_hour_weekstatus.csv")
save(monthly, "monthly_summary.csv")
save(by_load, "load_type_summary.csv")

# ----------------------------------------------------------------------------
# 4. PEAK-LOAD ANALYSIS (feeds the peak alerts feature)
# ----------------------------------------------------------------------------
title("4. PEAK-LOAD ANALYSIS")
peak_thr = np.percentile(df["kw"], PEAK_PERCENTILE)
peaks = df[df["kw"] >= peak_thr]
print(f"Peak threshold (P{PEAK_PERCENTILE}): {peak_thr:,.1f} kW -> {len(peaks):,} readings above it")
print("Hours of day where these peaks happen (count):")
print(peaks.groupby("hour").size().to_string())
print("\nTop 10 peak readings:")
print(df.nlargest(10, "kw")[["kw", "kwh", "load_type", "day_name"]].to_string())
save(df.nlargest(50, "kw")[["kw", "kwh", "load_type", "day_name"]], "top_peaks.csv")

# ----------------------------------------------------------------------------
# 5. POWER FACTOR
# ----------------------------------------------------------------------------
title("5. POWER FACTOR")
# Idle/base load (~4 kWh per 15 min) always has a poor PF, so judge PF only while the plant is working
active = df[df["load_type"] != "Light_Load"]
low_pf = active[active["pf_lag"] < PF_LIMIT]
print(f"Working-load readings (Medium + Maximum): {len(active):,}")
print(f"Working-load readings with lagging PF < {PF_LIMIT:.0f}%: {len(low_pf):,} ({len(low_pf) / len(active):.1%})")
print("Low-PF readings by load type:")
print(low_pf["load_type"].value_counts().to_string())
print(f"Energy-weighted average lagging PF (working load): "
      f"{np.average(active['pf_lag'], weights=active['kwh']):.2f}%")
idle = df[df["load_type"] == "Light_Load"]
print(f"Light-load (idle) readings with lagging PF < {PF_LIMIT:.0f}%: {(idle['pf_lag'] < PF_LIMIT).mean():.1%}")
print(f"Readings with leading reactive power > 0: {(df['kvarh_lead'] > 0).sum():,} "
      f"(mostly light-load / night)")

# ----------------------------------------------------------------------------
# 6. COST AND CO2 (estimates only)
# ----------------------------------------------------------------------------
title("6. COST & CO2 ESTIMATES")
print(f"Tariff used: {TARIFF_PER_KWH} per kWh  <-- PLACEHOLDER, replace with the confirmed tariff")
df["cost"] = df["kwh"] * TARIFF_PER_KWH
print(f"Estimated annual energy cost (placeholder units): {df['cost'].sum():,.0f}")
print(f"Estimated cost by month:\n{df.groupby('month')['cost'].sum().to_string()}")

co2_total = df["co2_t"].sum()
implied_factor = co2_total / total_kwh * 1000      # kgCO2 per kWh
print(f"\nCO2 in dataset: {co2_total:,.1f} tCO2 -> implied factor ~ {implied_factor:.3f} kgCO2/kWh")
print("NOTE: this factor belongs to the dataset's own source (a Korean steel plant, 2018). "
      "Do NOT use it for Egypt. SYNAPSE must use a documented, dated Egyptian grid factor.")
EMISSION_FACTOR_KG_PER_KWH = implied_factor       # replace with the confirmed factor
df["co2_est_kg"] = df["kwh"] * EMISSION_FACTOR_KG_PER_KWH
print(f"Recomputed CO2 from kWh with that factor: {df['co2_est_kg'].sum() / 1000:,.1f} tCO2 "
      f"(finer resolution than the rounded CO2 column)")

# ----------------------------------------------------------------------------
# 7. BASELINE PROFILE + ANOMALY PREVIEW
# ----------------------------------------------------------------------------
title("7. BASELINE & ANOMALY PREVIEW (z-score)")
# Baseline = mean/std of kWh for each (weekday-or-weekend, hour, minute-of-hour) slot.
df["slot"] = df["week_status"] + "_" + df.index.strftime("%H:%M")
base = df.groupby("slot")["kwh"].agg(["mean", "std"]).rename(columns={"mean": "base_mean", "std": "base_std"})
df = df.join(base, on="slot")
df["z"] = (df["kwh"] - df["base_mean"]) / df["base_std"].replace(0, np.nan)
df["dev_pct"] = 100 * (df["kwh"] - df["base_mean"]) / df["base_mean"].replace(0, np.nan)

anom = df[df["z"].abs() > Z_THRESHOLD]
print(f"Readings with |z| > {Z_THRESHOLD}: {len(anom):,} ({len(anom) / len(df):.2%})")
print("Direction: high =", int((anom['z'] > 0).sum()), "| low =", int((anom['z'] < 0).sum()))
print("\nLargest deviations from baseline:")
print(df.reindex(df["z"].abs().nlargest(10).index)[["kwh", "base_mean", "z", "load_type", "day_name"]].to_string())
print("\nDays with the highest total deviation from the baseline (investigate these first):")
daily_dev = df.groupby(df.index.date)["z"].apply(lambda s: s.abs().sum()).nlargest(10)
print(daily_dev.to_string())
print("\nThis is NOT fault detection: an anomaly only means 'different from normal'. "
      "Public holidays, shutdowns, or production changes will show up here too.")
save(anom[["kwh", "base_mean", "base_std", "z", "load_type"]], "anomaly_preview.csv")

# ----------------------------------------------------------------------------
# 8. NAIVE FORECASTING BASELINES (the bar for XGBoost)
# ----------------------------------------------------------------------------
title("8. FORECASTING BASELINES (chronological split)")
y = df["kwh"]
n_test = int(len(df) * TEST_FRACTION)
split_time = df.index[-n_test]
print(f"Train: {df.index[0].date()} -> {df.index[-n_test - 1].date()} | "
      f"Test: {split_time.date()} -> {df.index[-1].date()}  ({n_test:,} readings)")

# Seasonal-profile baseline computed ONLY from the training period
train = df.iloc[:-n_test]
prof = train.groupby("slot")["kwh"].mean()

preds = {
    "persistence (t-1 = 15 min ago)": y.shift(1),
    "same time yesterday (t-96)": y.shift(96),
    "same time last week (t-672)": y.shift(672),
    "train profile (weekday/weekend x time)": df["slot"].map(prof),
}


def metrics(actual, pred):
    ok = ~(actual.isna() | pred.isna())
    e = actual[ok] - pred[ok]
    mae = np.mean(np.abs(e))
    rmse = np.sqrt(np.mean(e ** 2))
    return mae, rmse


rows = []
test_y = y.iloc[-n_test:]
for name, p in preds.items():
    mae, rmse = metrics(test_y, p.iloc[-n_test:])
    rows.append({"method": name, "MAE_kWh": mae, "RMSE_kWh": rmse})
forecast_table = pd.DataFrame(rows).set_index("method").sort_values("MAE_kWh")
print(forecast_table.to_string())
print("\nTarget for XGBoost: beat the best row above on the same test period (MAE and RMSE).")
print("MAPE is avoided on purpose: kWh is often near 0 at night, so percentage error explodes.")
save(forecast_table, "forecast_baselines.csv")

# ----------------------------------------------------------------------------
# 9. CORRELATIONS + DECISION SUMMARY
# ----------------------------------------------------------------------------
title("9. CORRELATIONS WITH kWh")
corr = df[["kwh", "kvarh_lag", "kvarh_lead", "pf_lag", "pf_lead", "nsm", "co2_t"]].corr()["kwh"].drop("kwh")
print(corr.sort_values(ascending=False).to_string())
print("\nCO2 is almost a copy of kWh (correlation ~1) -> never use CO2 as a feature to predict kWh (leakage).")

title("10. WHAT THIS MEANS FOR DECISIONS")
best = forecast_table.index[0]
night_hours = df[(df["hour"] < 7)]["kwh"].mean()
peak_hours = df[df["hour"].isin(range(9, 12))]["kwh"].mean()
print(f"""
- Operating pattern: strong daily and weekly cycle (night ~{night_hours:.1f} kWh/15min vs mid-morning
  ~{peak_hours:.1f}); weekends much lower. Forecast features must include hour, day-of-week, lags.
- Peak alerts: P{PEAK_PERCENTILE} threshold = {peak_thr:,.0f} kW; decide the real alert threshold
  with the plant (contracted demand / tariff demand rules).
- Power factor: {len(low_pf) / len(active):.0%} of working-load readings are below {PF_LIMIT:.0f}% lagging PF
  -> candidate for a 'low PF' alert (PF penalties/limits depend on the tariff - to be checked).
- Baseline: best naive forecaster here is '{best}'
  (MAE {forecast_table.iloc[0]['MAE_kWh']:.2f} kWh). XGBoost is only worthwhile if it beats this.
- Anomalies: {len(anom):,} readings deviate > {Z_THRESHOLD} sigma from the weekday/weekend baseline;
  Isolation Forest results should be compared against this simple method.
- Missing for real decisions: confirmed Egyptian tariff, confirmed grid emission factor,
  holiday/shutdown calendar, and any maintenance labels (this dataset has none -> no fault classification).
- Dataset limits: one steel plant, one year (2018), electrical data only. No vibration/pressure/flow/
  temperature, so it cannot represent the water-pump testbed. Keep it as a separate energy dataset.
""")
print(f"All tables saved in: {OUT_DIR}")
