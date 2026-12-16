# Model Evaluation – NEXORA SYNAPSE Phase 1

Generated: 2026-12-16 15:19

---

## 1. Models Trained

| Model | Dataset | Task |
|-------|---------|------|
| Persistence baseline (t-1) | Steel Industry Energy | Forecasting |
| Seasonal naive baseline (t-96) | Steel Industry Energy | Forecasting |
| XGBoost regressor | Steel Industry Energy | Forecasting |
| Z-score (per-sensor) | SKAB | Anomaly detection |
| Isolation Forest | SKAB | Anomaly detection |

---

## 2. Steel Energy Forecasting

### Dataset Split (chronological, no shuffle)

- Train: 2018-01-08 → 2018-09-15 (24,057 rows)
- Validation: 2018-09-15 → 2018-11-08 (5,155 rows)
- Test: 2018-11-08 → 2019-01-01 (5,156 rows)

### Features Used

- Calendar: hour, day-of-week, month, ISO week, is_weekend, NSM
- Circular encodings: sin/cos of hour, day-of-week, month
- Lag features: kwh at t-1, t-2, t-3, t-4, t-8, t-12, t-96, t-192, t-672
- Rolling statistics (mean, std, max) over windows of 4, 8, 96, 672 intervals
- Lagged load-type dummies (shifted 1 step)

**No contemporaneous sensor values are used (would cause leakage in live deployment).**

### Test-Set Metrics (last ~15% of 2018 chronologically)

| model                 |   n_evaluated |     mae |    rmse |   mape |   mape_excluded_zeros |
|:----------------------|--------------:|--------:|--------:|-------:|----------------------:|
| Persistence (t-1)     |          5156 |  4.9954 | 11.6387 |  19.29 |                     0 |
| Seasonal naive (t-96) |          5156 | 14.6174 | 26.9966 | 137.78 |                     0 |
| XGBoost               |          5156 |  3.9423 |  8.0178 |  20.21 |                     0 |

> MAPE is computed excluding rows where actual kWh < 0.1 (near-zero readings at night would
> produce artificially inflated percentages).  Excluded row counts are stored in
> `models/steel/xgboost_steel_energy_metadata.json`.

---

## 3. SKAB Anomaly Detection

### Protocol

- Train on first 40% of each labelled file (assumed normal).
- Evaluate on the remaining rows (which contain the labelled anomalies).
- Chronological split, no shuffling.
- Features: all 8 sensor columns (acc1, acc2, curr, pres, temp, therm, volt, flow).

### Per-file Results

| file      | model           |   precision |   recall |     f1 |   n_true_anomaly |   n_pred_anomaly |
|:----------|:----------------|------------:|---------:|-------:|-----------------:|-----------------:|
| valve1/0  | z-score         |      0.6667 |   0.8628 | 0.7522 |              401 |              519 |
| valve1/0  | IsolationForest |      0.5801 |   0.3342 | 0.4241 |              401 |              231 |
| valve1/1  | z-score         |      0.5337 |   0.4925 | 0.5123 |              402 |              371 |
| valve1/1  | IsolationForest |      0.7553 |   0.4453 | 0.5603 |              402 |              237 |
| valve1/10 | z-score         |      0.9105 |   0.8878 | 0.899  |              401 |              391 |
| valve1/10 | IsolationForest |      0.8113 |   0.6434 | 0.7177 |              401 |              318 |
| valve1/11 | z-score         |      0.7094 |   0.7343 | 0.7217 |              399 |              413 |
| valve1/11 | IsolationForest |      0.6727 |   0.4637 | 0.549  |              399 |              275 |
| valve1/12 | z-score         |      0.6695 |   1      | 0.802  |              399 |              596 |
| valve1/12 | IsolationForest |      0.707  |   0.9373 | 0.806  |              399 |              529 |
| valve1/13 | z-score         |      0.9908 |   0.812  | 0.8926 |              399 |              327 |
| valve1/13 | IsolationForest |      0.8418 |   0.8271 | 0.8344 |              399 |              392 |
| valve1/14 | z-score         |      0.9806 |   0.7619 | 0.8575 |              399 |              310 |
| valve1/14 | IsolationForest |      0.8397 |   0.604  | 0.7026 |              399 |              287 |
| valve1/15 | z-score         |      0.8139 |   0.9307 | 0.8684 |              404 |              462 |
| valve1/15 | IsolationForest |      0.6907 |   0.4035 | 0.5094 |              404 |              236 |
| valve1/2  | z-score         |      0.3333 |   0.4154 | 0.3699 |              337 |              420 |
| valve1/2  | IsolationForest |      0.5655 |   0.2433 | 0.3402 |              337 |              145 |
| valve1/3  | z-score         |      0.995  |   0.4975 | 0.6634 |              404 |              202 |
| valve1/3  | IsolationForest |      0.875  |   0.1906 | 0.313  |              404 |               88 |
| valve1/4  | z-score         |      0.5399 |   0.5817 | 0.56   |              349 |              376 |
| valve1/4  | IsolationForest |      0.8039 |   0.4699 | 0.5931 |              349 |              204 |
| valve1/5  | z-score         |      0.6698 |   0.871  | 0.7573 |              403 |              524 |
| valve1/5  | IsolationForest |      0.7036 |   0.5831 | 0.6377 |              403 |              334 |
| valve1/6  | z-score         |      0.5605 |   0.5951 | 0.5772 |              405 |              430 |
| valve1/6  | IsolationForest |      0.8577 |   0.5951 | 0.7026 |              405 |              281 |
| valve1/7  | z-score         |      0.8418 |   0.7753 | 0.8072 |              405 |              373 |
| valve1/7  | IsolationForest |      0.6232 |   0.2123 | 0.3168 |              405 |              138 |
| valve1/8  | z-score         |      0.6797 |   0.8275 | 0.7463 |              400 |              487 |
| valve1/8  | IsolationForest |      0.7243 |   0.775  | 0.7488 |              400 |              428 |
| valve1/9  | z-score         |      0.5964 |   1      | 0.7472 |              402 |              674 |
| valve1/9  | IsolationForest |      0.6205 |   0.602  | 0.6111 |              402 |              390 |
| valve2/0  | z-score         |      0.5786 |   0.5888 | 0.5836 |              394 |              401 |
| valve2/0  | IsolationForest |      0.6494 |   0.7005 | 0.674  |              394 |              425 |
| valve2/1  | z-score         |      0.8963 |   0.7267 | 0.8027 |              333 |              270 |
| valve2/1  | IsolationForest |      0.5855 |   0.3393 | 0.4297 |              333 |              193 |
| valve2/2  | z-score         |      0.5439 |   0.7848 | 0.6425 |              395 |              570 |
| valve2/2  | IsolationForest |      0.734  |   0.6987 | 0.716  |              395 |              376 |
| valve2/3  | z-score         |      0.9035 |   0.8532 | 0.8776 |              395 |              373 |
| valve2/3  | IsolationForest |      0.8687 |   0.8709 | 0.8698 |              395 |              396 |
| other/1   | z-score         |      0.749  |   1      | 0.8565 |              188 |              251 |
| other/1   | IsolationForest |      0.6866 |   0.734  | 0.7095 |              188 |              201 |
| other/10  | z-score         |      0.7605 |   0.9266 | 0.8354 |              586 |              714 |
| other/10  | IsolationForest |      0.7689 |   0.8686 | 0.8157 |              586 |              662 |
| other/11  | z-score         |      0.7187 |   0.98   | 0.8293 |              451 |              615 |
| other/11  | IsolationForest |      0.8124 |   0.816  | 0.8142 |              451 |              453 |
| other/12  | z-score         |      0.59   |   0.8058 | 0.6813 |              309 |              422 |
| other/12  | IsolationForest |      0.6085 |   0.7896 | 0.6873 |              309 |              401 |
| other/13  | z-score         |      0      |   0      | 0      |              265 |                3 |
| other/13  | IsolationForest |      0.4824 |   0.1547 | 0.2343 |              265 |               85 |
| other/14  | z-score         |      0.7957 |   0.9801 | 0.8783 |              302 |              372 |
| other/14  | IsolationForest |      0.7908 |   0.9636 | 0.8687 |              302 |              368 |
| other/2   | z-score         |      0      |   0      | 0      |              176 |               18 |
| other/2   | IsolationForest |      0.1622 |   0.1023 | 0.1254 |              176 |              111 |
| other/3   | z-score         |      0.7249 |   0.9598 | 0.8259 |              398 |              527 |
| other/3   | IsolationForest |      0.7168 |   0.6106 | 0.6594 |              398 |              339 |
| other/4   | z-score         |      0.9372 |   0.9443 | 0.9407 |              395 |              398 |
| other/4   | IsolationForest |      0.7967 |   0.7443 | 0.7696 |              395 |              369 |
| other/5   | z-score         |      0.6833 |   1      | 0.8119 |              410 |              600 |
| other/5   | IsolationForest |      0.657  |   0.5512 | 0.5995 |              410 |              344 |
| other/6   | z-score         |      0.7191 |   1      | 0.8366 |              402 |              559 |
| other/6   | IsolationForest |      0.75   |   0.9701 | 0.846  |              402 |              520 |
| other/7   | z-score         |      0.7362 |   0.9971 | 0.847  |              347 |              470 |
| other/7   | IsolationForest |      0.7967 |   0.9827 | 0.88   |              347 |              428 |
| other/8   | z-score         |      0.5565 |   0.6352 | 0.5933 |              403 |              460 |
| other/8   | IsolationForest |      0.5802 |   0.4938 | 0.5335 |              403 |              343 |
| other/9   | z-score         |      0.6963 |   0.995  | 0.8193 |              401 |              573 |
| other/9   | IsolationForest |      0.6723 |   0.9975 | 0.8032 |              401 |              595 |

### Aggregated Results (mean across files with positive labels)

See `reports/skab/anomaly_detection_aggregated.csv`.

---

## 4. Baseline Comparisons

### Steel Forecasting

The XGBoost model is compared against:
1. **Persistence (t-1)** – predicts the previous 15-min reading.
2. **Seasonal naive (t-96)** – predicts the same time 24 hours ago.

A lower MAE and RMSE than both baselines on the same test set confirms the XGBoost model adds value.

### SKAB Anomaly Detection

The Isolation Forest is compared against the **z-score statistical baseline**
(flag any row where any sensor exceeds 3 standard deviations from the training mean).

---

## 5. Limitations

- **Steel dataset**: One Korean steel plant, one year (2018). Electrical data only.
  No production records, maintenance logs, or holiday calendar.
  Load_Type labels are inconsistent in ~1,530 rows.

- **SKAB dataset**: Small water-pump test rig, lab conditions.
  Anomaly-free operating regime (flow ≈ 125 L/min) differs from valve files (flow ≈ 32 L/min),
  so cross-subset training is avoided.
  Contamination parameter for Isolation Forest is a fixed estimate (0.05).

- **MAPE**: Excluded when kWh ≈ 0 (night readings) to avoid exploding percentages.

- **No deep-learning models** (LSTM, autoencoder) in Phase 1 – scope is limited to
  classical ML and statistical baselines as specified.


---

## 6. Files Created

| File | Description |
|------|-------------|
| `src/config.py` | Central configuration |
| `src/utils.py` | Shared utilities (metrics, logging, I/O) |
| `src/steel_data.py` | Steel data loader and splitter |
| `src/steel_features.py` | Feature engineering for forecasting |
| `src/steel_eda.py` | Steel EDA pipeline |
| `src/steel_forecast.py` | Forecasting models (baselines + XGBoost) |
| `src/steel_peak_alerts.py` | Peak-load detection and alert generation |
| `src/skab_data.py` | SKAB data loader |
| `src/skab_eda.py` | SKAB EDA pipeline |
| `src/skab_anomaly.py` | SKAB anomaly detection (z-score + IF) |
| `src/run_phase1.py` | Master runner |
| `tests/test_phase1.py` | Unit and integration tests |
| `docs/PROJECT_AUDIT.md` | Repository audit |
| `docs/WORKLOG.md` | Work log (updated) |
| `docs/MODEL_EVALUATION.md` | This file |
| `reports/STEEL_DATA_ANALYSIS.md` | Steel EDA report |
