# Steel Industry Energy Dataset – Exploratory Data Analysis
## NEXORA SYNAPSE Phase 1

Generated automatically by `src/steel_eda.py`.

---

## 1. Dataset Overview

| Item | Value |
|------|-------|
| File | Steel_industry_data.csv |
| Source | UCI ML Repository (Sathishkumar et al., 2021, doi: 10.24432/C52G8C) |
| Rows | 35,040 |
| Columns | 18 (after feature engineering) |
| Period | 2018-01-01 → 2019-01-01 |
| Sampling | 15-minute intervals |
| Missing values | 0 |
| Duplicate rows | 0 |
| Missing timestamps | 0 |
| Stuck readings (≥8 consec, kWh>1) | 8 |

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

|            |    mean |     std |   min |   25% |    50% |     75% |    max |   skew |
|:-----------|--------:|--------:|------:|------:|-------:|--------:|-------:|-------:|
| kwh        |  27.387 |  33.444 |     0 |  3.2  |   4.57 |  51.238 | 157.18 |  1.197 |
| kvarh_lag  |  13.035 |  16.306 |     0 |  2.3  |   5    |  22.64  |  96.91 |  1.438 |
| kvarh_lead |   3.871 |   7.424 |     0 |  0    |   0    |   2.09  |  27.76 |  1.734 |
| pf_lag     |  80.578 |  18.921 |     0 | 63.32 |  87.96 |  99.022 | 100    | -0.606 |
| pf_lead    |  84.368 |  30.457 |     0 | 99.7  | 100    | 100     | 100    | -1.512 |
| co2_t      |   0.012 |   0.016 |     0 |  0    |   0    |   0.02  |   0.07 |  1.149 |
| kw         | 109.548 | 133.778 |     0 | 12.8  |  18.28 | 204.95  | 628.72 |  1.197 |

## 4. Energy Consumption Distribution

- Mean consumption per 15-min interval: **27.39 kWh**
- Maximum: **157.18 kWh**
- P95 (peak threshold): **99.04 kWh** (396.2 kW avg demand)
- Distribution is right-skewed (skew ≈ 1.20), with a prominent low-consumption
  mode (Light_Load / night) and a long right tail from production periods.

See: `reports/figures/steel/01_kwh_distribution.png`

## 5. Daily and Weekly Patterns

- Weekday consumption is substantially higher than weekend consumption.
- Demand rises steeply from ~06:00, peaks between 09:00–11:00, and drops off after 17:00.
- Saturday shows moderate activity; Sunday is close to night-time levels.
- The 7-day rolling mean reveals seasonal variation: summer months have higher peak demand.

See: `reports/figures/steel/03_hourly_profile.png`, `04_weekly_heatmap.png`

## 6. Load Type Analysis

| load_type    |   readings |   energy_kwh |   mean_kwh |   max_kwh |   mean_pf_lag |   time_pct |   energy_pct |
|:-------------|-----------:|-------------:|-----------:|----------:|--------------:|-----------:|-------------:|
| Light_Load   |      18072 |       155893 |       8.63 |    140.29 |         69.68 |      51.58 |        16.24 |
| Maximum_Load |       7272 |       430977 |      59.27 |    151.67 |         91.01 |      20.75 |        44.91 |
| Medium_Load  |       9696 |       372767 |      38.45 |    157.18 |         93.06 |      27.67 |        38.84 |

- **Light_Load** dominates time share (~51.6% of readings) but contributes disproportionately less energy.
- **Maximum_Load** readings carry the highest mean and peak kWh.
- Some Light_Load rows have kWh > 30 (label appears inconsistent with consumption level).

## 7. Monthly Patterns

|     |   energy_kwh |   peak_kw |   mean_kw |
|:----|-------------:|----------:|----------:|
| Jan |     126182   |     612.6 |     169.6 |
| Feb |      91552.1 |     582   |     136.2 |
| Mar |      80233   |     605.2 |     107.8 |
| Apr |      78769.4 |     556.1 |     109.4 |
| May |      79059.5 |     560.2 |     106.3 |
| Jun |      65404.6 |     535.4 |      90.8 |
| Jul |      81674.5 |     486.7 |     109.8 |
| Aug |      68559.3 |     534.8 |      92.1 |
| Sep |      57883.3 |     510.5 |      80.4 |
| Oct |      84664.5 |     557.7 |     113.8 |
| Nov |      86217.5 |     628.7 |     119.7 |
| Dec |      59437.1 |     596.7 |      79.9 |

## 8. Peak Load Analysis

- P95 threshold: **396.2 kW** average demand over a 15-min window.
- Peaks are concentrated during morning production hours (08:00–12:00).
- Maximum_Load type accounts for most peak readings.

Top 5 peak events:
| timestamp           |    kw |   kwh | load_type    | day_name   |
|:--------------------|------:|------:|:-------------|:-----------|
| 2018-11-22 09:45:00 | 628.7 | 157.2 | Medium_Load  | Thursday   |
| 2018-01-15 13:45:00 | 612.6 | 153.1 | Medium_Load  | Monday     |
| 2018-11-27 11:00:00 | 606.7 | 151.7 | Maximum_Load | Tuesday    |
| 2018-03-23 09:15:00 | 605.2 | 151.3 | Medium_Load  | Friday     |
| 2018-01-18 17:30:00 | 598.6 | 149.6 | Maximum_Load | Thursday   |

See: `reports/figures/steel/`

## 9. Power Factor Analysis

- Working-load readings (Medium + Maximum) with lagging PF < 90%: **4,875** (28.7%)
- Light-load / idle readings routinely show poor lagging PF – this is expected when the load is small
  relative to installed reactive power (motors at light duty, idle transformers).
- Energy-weighted average lagging PF (working load): 91.72%

See: `reports/figures/steel/08_pf_scatter.png`

## 10. Correlation Analysis

- Strongest correlation with kWh: **co2_t** (r = 0.988)
- `co2_t` is effectively a rounded copy of `kwh` (r ≈ 1.0) – never use it as a model input.
- `nsm` (time-of-day) and `hour` correlate moderately, confirming the daily cycle.

See: `reports/figures/steel/07_correlation_heatmap.png`

## 11. Anomaly Preview (z-score)

- Baseline: mean and std of kWh for each (Weekday/Weekend × HH:MM) slot, computed on the full dataset.
- Readings with |z| > 3.0: **598** (1.71% of all readings)
  - High anomalies: 598
  - Low anomalies: 0
- These are statistical deviations, NOT confirmed faults.
  Production changes, holidays, and shutdowns will appear here.

## 12. Key Findings

1. The dataset is complete (no missing values, 0 duplicate rows).
2. Strong daily cycle: night ≈ 3–5 kWh/interval, morning peak ≈ 20–90 kWh/interval.
3. Weekends consume ~65% less energy than weekdays on average.
4. Total annual energy: **959,637 kWh** (960 MWh).
5. P95 peak = 396 kW; a small fraction of readings (5%) drive a disproportionate demand charge risk.
6. `co2_t` must NOT be used as a forecasting feature (data leakage – it is proportional to kWh).
7. Persistence and seasonal-naive baselines are the floor XGBoost must beat.

## 13. Limitations

- One plant, one year (2018, South Korea). Results may not generalise to Egyptian facilities.
- No production volume or maintenance records to contextualise anomalies.
- Load_Type labels are externally assigned and inconsistent in ~1,530 rows.
- CO₂ column is too coarse (rounded to 0.01 tCO₂) and uses an undisclosed emission factor.
