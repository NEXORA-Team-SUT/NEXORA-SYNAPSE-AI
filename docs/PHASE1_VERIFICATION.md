# Phase 1 Verification Audit
## NEXORA SYNAPSE – Pre-Phase 2 Inspection

**Audited:** 2025-01  
**Method:** Source code inspection + targeted runtime checks against the actual
dataset and saved artefacts. No claim is made without code evidence.

---

## Check 1 — Data Leakage in Feature Engineering

**Verdict: PASS**

**Source files:** `src/steel_features.py`, `src/steel_data.py`

**What was inspected:**

| Feature group | Implementation | Leakage risk |
|---|---|---|
| Calendar (hour, dow, month, week, is_weekend, nsm) | Derived from timestamp index only | None |
| Circular encodings (hour_sin/cos, dow_sin/cos, month_sin/cos) | Derived from calendar features | None |
| Lag features (kwh_lag1 … kwh_lag672) | `df["kwh"].shift(lag)` | None — all lags are strictly past |
| Rolling statistics (roll_mean_4/8/96/672 etc.) | `df["kwh"].shift(1).rolling(w)` | None — the `.shift(1)` moves the window one step back before rolling, so the current row's value is never included |
| Load-type dummies | `pd.get_dummies(...).shift(1)` | None — lagged by 1 step |

**Verified by runtime check:**

```
First X row (pos 672 in df, timestamp 2018-01-08 00:15:00):
  kwh_lag1 stored : 3.2800
  kwh at pos-1    : 3.2800   match=True

  roll_mean_4 stored                 : 3.3950
  manual mean of kwh[pos-4 : pos]    : 3.3950   match=True

  lt_Light_Load at X row 0           : 1.0
  load_type dummy at df[pos-1]       : 1.0 (True)  match=True
```

No contemporaneous sensor values (`kvarh_lag`, `pf_lag`, `co2_t`, etc.) are included as features. The docstring explicitly states this and the code confirms it.

**No correction required.**

---

## Check 2 — Train / Validation / Test Time Ranges

**Verdict: PASS**

**Source file:** `src/steel_forecast.py` (lines 240–258)

The split is applied to the feature matrix `X` (34,368 rows — 672 rows were
dropped at the start to satisfy the longest lag, `kwh_lag672`), not to the raw
35,040-row DataFrame.

```
Config: STEEL_TRAIN_FRAC = 0.70, STEEL_VAL_FRAC = 0.15
Feature matrix: 34,368 rows

n_train = int(34368 * 0.70) = 24,057
n_val   = int(34368 * 0.15) =  5,155
n_test  = 34368 - 24057 - 5155 = 5,156
```

| Split | Rows | First timestamp | Last timestamp |
|-------|------|-----------------|----------------|
| Train | 24,057 | 2018-01-08 00:15 | 2018-09-15 14:15 |
| Validation | 5,155 | 2018-09-15 14:30 | 2018-11-08 07:00 |
| Test | 5,156 | 2018-11-08 07:15 | 2019-01-01 00:00 |

**Strict ordering verified:**
- `train_end (2018-09-15 14:15) < val_start (2018-09-15 14:30)` → True
- `val_end (2018-11-08 07:00) < test_start (2018-11-08 07:15)` → True

The validation set is used only for XGBoost early-stopping (passed to
`eval_set` in `model.fit()`). It is not used to tune any threshold that is
then applied to the test set.

**No correction required.**

---

## Check 3 — Peak-Load kW Threshold Unit Conversion

**Verdict: PASS**

**Source file:** `src/steel_data.py` (line: `df["kw"] = df["kwh"] / STEEL_INTERVAL_HOURS`)  
**Config:** `STEEL_INTERVAL_HOURS = 0.25` (`src/config.py`)

**Derivation:**

The dataset records energy in kWh consumed during each 15-minute window.
Average power demand over that window is:

```
kW = kWh / hours = kWh / 0.25 = kWh × 4
```

This is the correct definition of average demand. It is *not* an instantaneous
watt reading — it is the constant power level that would have consumed the same
energy over the same interval.

**Verified by runtime check:**

```
Row 0:  kwh = 3.1700,  kw = 3.17 / 0.25 = 12.68 kW   ✓

Training P95:
  P95 of kw  column: 408.62 kW
  P95 of kwh column: 102.16 kWh
  102.16 / 0.25     = 408.62 kW   ✓  (match to 0.01 kW)
```

The reported P95 threshold of **408.6 kW** is correctly derived from the kWh
readings. The conversion is arithmetically exact.

**No correction required.**

---

## Check 3a — Split Boundary Discrepancy: Peak Alerts vs Forecaster

**Verdict: WARNING (cosmetic inconsistency, no correctness impact)**

**Source files:** `src/steel_peak_alerts.py` (line: `n_train = int(len(df) * STEEL_TRAIN_FRAC)`),  
`src/steel_forecast.py` (line: `n_train = int(len(X) * STEEL_TRAIN_FRAC)`)

The two modules apply the same `STEEL_TRAIN_FRAC = 0.70` to different base
counts:

| Module | Base count | n_train | Train ends at |
|--------|-----------|---------|---------------|
| `steel_peak_alerts.py` | 35,040 (full df) | 24,528 | 2018-09-13 12:00 |
| `steel_forecast.py` | 34,368 (after warmup) | 24,057 | 2018-09-15 14:15 |
| Difference | 672 rows | 471 rows | ~2 calendar days |

The P95 values computed from these two windows differ by **4.24 kW**
(408.62 kW vs 404.38 kW) — negligible for alert threshold purposes.

**Is this a leakage problem?** No. Both windows contain only past data
relative to any detection event. The P95 is used as a fixed reference
threshold, not as a feature in a supervised model.

**Is this a reproducibility problem?** It is a minor inconsistency: anyone
re-running `steel_peak_alerts.py` standalone will get a training boundary
2 days earlier than the forecaster's boundary, with no explanation in the
code. This should be corrected in Phase 2 so both modules derive `n_train`
from the same base.

**Required correction for Phase 2:** Align `steel_peak_alerts.py` to use the
feature-matrix row count (34,368) as the base, or add a comment explaining
the deliberate difference.

---

## Check 4 — SKAB: 35 Files Loaded, 34 Evaluated

**Verdict: PASS**

**Source file:** `src/skab_data.py`, `src/skab_anomaly.py`

SKAB contains 35 CSV files across four subsets:

| Subset | Files | Has anomaly labels? |
|--------|-------|---------------------|
| anomaly-free | 1 | No (`anomaly` column absent in source CSV) |
| valve1 | 16 | Yes |
| valve2 | 4 | Yes |
| other | 14 | Yes |
| **Total** | **35** | 34 labelled |

`skab_data.py` loads all 35 files and adds `anomaly=0` and `changepoint=0`
to the anomaly-free file (lines 55–58 in `_load_one`). This is correct — it
makes the DataFrame schema uniform and explicitly marks all anomaly-free rows
as label 0.

`skab_anomaly.py` evaluates only the three labelled subsets:

```python
labelled_subsets = ["valve1", "valve2", "other"]
for subset in labelled_subsets:
    ...
```

The anomaly-free file is loaded (included in `df_all`) but excluded from the
evaluation loop because there are no ground-truth anomaly labels to evaluate
against. This is correct design.

**Verified at runtime:**

```
Total SKAB files loaded          : 35
Labelled (non anomaly-free) files: 34
anomaly-free anomaly labels      : 0  ✓
```

One Isolation Forest model is saved per labelled file → 34 models. The
anomaly-free file generates no model, hence 34 saved models.

**No correction required.**

---

## Check 5 — SKAB Chronological Evaluation

**Verdict: PASS with one WARNING (file other/2)**

**Source file:** `src/skab_anomaly.py`, `evaluate_file()` (lines 169–203)

**Protocol:**
```python
n_train = max(50, int(n * SKAB_NORMAL_TRAIN_FRAC))  # SKAB_NORMAL_TRAIN_FRAC = 0.40
train   = file_df.iloc[:n_train]   # first 40% — strictly past
test    = file_df.iloc[n_train:]   # remaining 60%
```

This is a strict chronological split with no shuffling. The scaler is fit
on `train` only (`scaler.fit_transform(train_df[SENSOR_COLS].values)`), and
`scaler.transform()` is used on the test set.

**Verified on valve1/0 (representative):**

```
File rows : 1147
n_train   : 458 (40%)
n_test    : 689 (60%)
Train ends : 2020-03-09 10:22:31
Test starts: 2020-03-09 10:22:32   strict order: True
Anomaly labels in train: 0 (0.00%)
Anomaly labels in test : 401
```

**WARNING — file `other/2`:**

```
other/2 total rows : 780
Anomaly starts at row 104 (timestamp 2020-03-01 16:34:10)
n_train            : max(50, int(780*0.40)) = 312
Anomaly labels in train: 208 of 312 (66.7%)
```

In `other/2`, the anomaly onset (row 104) falls well within the training
window. The first 40% of this file is **not** normal-only — it contains
208 anomalous rows. As a result:

- The z-score baseline is fit on contaminated data, shifting its mean toward
  anomalous values and reducing sensitivity.
- The Isolation Forest is told `contamination=0.05` but the actual training
  contamination is 66.7%.
- The result for `other/2` was `F1=0.000` (z-score) and `F1=0.125`
  (Isolation Forest) — the worst of all 34 files.

This is a **data-quality issue in the SKAB dataset itself**, not a code
bug. The SKAB README does not guarantee that all files start with a normal
segment. The assumption `SKAB_NORMAL_TRAIN_FRAC = 0.40` is documented in
`config.py` but is incorrect for `other/2`.

**Required correction for Phase 2:** Add a per-file check: if the training
portion contains more than a small number of anomaly labels (e.g. >5%),
log a warning and either skip that file or adjust the split to use only
pre-anomaly rows.

---

## Check 6 — Failed Commands: Cause and Impact

**Verdict: PASS (all failures were terminal encoding or API incompatibility; no numeric result was affected)**

Nine failure events occurred across two intermediate runs. The third and
final run (`python src/run_phase1.py` with `PYTHONUTF8=1`) exited with
code 0 and produced all expected artefacts.

| # | Failure | Cause | Affected step | Numeric result changed? |
|---|---------|--------|---------------|------------------------|
| 1 | `UnicodeEncodeError: '\u2192'` in logger | Windows cp1252 terminal; arrow char in log message string | Steel EDA `eda_overview()` raised before saving CSVs/figures | Yes — CSVs and figures not saved in run 1 |
| 2 | Same `\u2192` in steel_forecast logger | Same cause | Only the log message failed; model training and evaluation had already completed | No |
| 3 | Same `\u2192` in peak-alert logger | Same cause | Threshold print failed; P95 had already been computed | Partial — alert CSV not saved |
| 4 | `Axes.boxplot() labels=` TypeError | matplotlib 3.9 renamed `labels` to `tick_labels` | SKAB EDA boxplot | Only that one figure; all CSVs saved |
| 5 | `tabulate` ImportError in `write_model_evaluation` | Pandas `to_markdown()` could not find `tabulate` in that subprocess context | `MODEL_EVALUATION.md` not written | No |
| 6–9 | Repeats of 1–5 in second run | Same root causes, partially fixed | Same as above | No |

**Fixes applied:**
- Arrow/≥ characters replaced with ASCII (`->`, `>=`) in all `print()` and `logger.info()` calls.
- `run_phase1.py` now redirects stdout/stderr to UTF-8 before any import.
- `utils.py` logger handler wraps `sys.stdout.buffer` in UTF-8.
- `boxplot(labels=...)` changed to `boxplot(tick_labels=...)` in both `steel_eda.py` and `skab_eda.py`.
- `PYTHONUTF8=1` env var documented as required on Windows.

**All saved artefacts (CSVs, model files, figures, reports) were produced by
the final successful run.** The forecast metrics in `forecast_results.csv`
and `xgboost_steel_energy_metadata.json` are consistent with each other and
with the console output of the final run.

---

## Check 7 — MAPE: Zero and Near-Zero Actual Values

**Verdict: PASS**

**Source file:** `src/utils.py`, `mape()` and `mape_safe()` (lines 46–68)

**Implementation:**

```python
def mape(actual, predicted, zero_threshold=0.1):
    mask = (np.abs(actual) >= zero_threshold) & ~(np.isnan(actual) | np.isnan(predicted))
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100.0)

def mape_safe(actual, predicted, zero_threshold=0.1):
    mask_valid   = ~(np.isnan(actual) | np.isnan(predicted))
    mask_nonzero = np.abs(actual) >= zero_threshold
    n_excluded   = int((mask_valid & ~mask_nonzero).sum())
    mape_val     = mape(actual, predicted, zero_threshold)
    return mape_val, n_excluded
```

Three safeguards are present:

1. Any row where `|actual| < 0.1 kWh` is excluded from the percentage
   calculation. This prevents division by near-zero from inflating MAPE.
2. NaN rows (from lag warm-up or missing predictions) are also excluded via
   `mask_valid`.
3. If *all* rows are excluded, `mape()` returns `float("nan")` rather than
   raising a ZeroDivisionError.

**Verified at runtime:**

```
Test set rows where kwh < 0.1  : 0 of 5156 (0.00%)
Test set rows where kwh == 0.0 : 0
mape_excluded_zeros (from metadata): 0
```

The steel test period (Nov–Jan) has no genuine zero-energy readings — the
plant always has some baseline load. The threshold is set conservatively at
0.1 kWh rather than exactly 0.0 to guard against floating-point artefacts.

**Unit test coverage:** `TestMetrics::test_mape_excludes_zero` and
`TestMetrics::test_mape_all_zero` both pass and directly test the
zero-exclusion behaviour.

**No correction required.**

---

## Check 8 — Test Suite Coverage of Actual Pipelines

**Verdict: WARNING (helper functions well-tested; end-to-end pipeline functions not covered by pytest)**

**Source file:** `tests/test_phase1.py` (39 tests)

**Coverage breakdown:**

| Function | Test class | Covers actual pipeline data? |
|----------|------------|------------------------------|
| `utils.mae/rmse/mape_safe` | `TestMetrics` (5 tests) | Synthetic data |
| `steel_data.load_steel` | `TestSteelData` (6 tests) | Real Steel CSV |
| `steel_data.chronological_split` | `TestChronologicalSplit` (3 tests) | Real Steel CSV |
| `steel_features.build_features` | `TestSteelFeatures` (6 tests) | Real Steel CSV |
| `steel_peak_alerts.classify_severity` | `TestPeakAlerts` (6 tests) | Synthetic thresholds |
| `skab_data.load_all_skab` | `TestSKABData` (7 tests) | Real SKAB files |
| `skab_anomaly.fit_zscore_baseline / predict_zscore` | `TestZScoreDetector` (2 tests) | Synthetic data |
| `skab_anomaly.train_isolation_forest / predict_isolation_forest` | `TestIsolationForest` (2 tests) | Synthetic data |
| `steel_data.load_steel + build_features` | `TestIntegrationSmoke` (2 tests) | Real data, no assertion on values |
| `skab_data.load_all_skab` | `TestIntegrationSmoke` | Real data, only size check |

**Not covered by pytest:**

| Function | Gap |
|----------|-----|
| `steel_forecast.train_xgboost` | No test trains the full XGBoost model |
| `steel_forecast.run_forecasting` | No end-to-end forecast test with metric assertions |
| `steel_peak_alerts.run_peak_alerts` | No test runs the full detection pipeline |
| `steel_peak_alerts.build_explanation` | No test checks explanation text generation |
| `skab_anomaly.run_anomaly_detection` | No end-to-end anomaly detection test |

The integration smoke tests (`TestIntegrationSmoke`) confirm that data loads
and features build without error, but make no numerical assertions on model
outputs or metrics.

**What this means in practice:** The numerical results (MAE=3.9423, F1=0.712
for z-score) are confirmed by the successful `run_phase1.py` execution and
saved artefacts, but they are not asserted inside the pytest suite. A
regression in model quality would not be caught by `pytest` alone.

**Required correction for Phase 2:** Add at least:
1. A test that trains XGBoost on a small synthetic series and asserts
   MAE < a known bound.
2. A test for `build_explanation` that checks required fields are present.
3. A test for `run_peak_alerts` that checks alert counts are plausible.

---

## Summary Table

| # | Check | Verdict | Required Correction |
|---|-------|---------|---------------------|
| 1 | Feature engineering leakage | **PASS** | None |
| 2 | Train/val/test time ranges | **PASS** | None |
| 3 | kW unit conversion | **PASS** | None |
| 3a | Split boundary discrepancy (peak vs forecast) | **WARNING** | Align base count in `steel_peak_alerts.py` to 34,368, or add comment |
| 4 | SKAB 35 files / 34 evaluated | **PASS** | None |
| 5 | SKAB chronological evaluation | **PASS** (WARNING for `other/2`) | Add per-file contamination check in Phase 2 |
| 6 | Nine failed commands | **PASS** (all fixed; no numeric result affected) | PYTHONUTF8=1 documented |
| 7 | MAPE zero-value safeguard | **PASS** | None |
| 8 | Test suite coverage | **WARNING** | Add end-to-end tests for XGBoost, peak alerts, and SKAB pipeline |

**No FAIL verdicts. Two WARNINGs require action in Phase 2 before those
components can be considered production-ready.**

---

## Appendix: Verification Commands Run

All commands executed with `PYTHONUTF8=1` from the project root.

```
python verify_checks.py          # unit conversion, split dates, file counts, MAPE
python -c "..."                  # contamination check across all 34 SKAB files
python -c "..."                  # split boundary discrepancy quantification
python -c "..."                  # saved artefact consistency check
python -m pytest tests/test_phase1.py -v   # 39/39 PASS
```

Saved artefacts confirmed consistent: `forecast_results.csv` and
`xgboost_steel_energy_metadata.json` both report MAE=3.9423, RMSE=8.0178,
MAPE=20.21%, mape_excluded_zeros=0.
