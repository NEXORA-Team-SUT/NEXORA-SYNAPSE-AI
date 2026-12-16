# Work Log – NEXORA SYNAPSE AI Part

| Date | What I did | Result / finding | Next step |
|---|---|---|---|
| 2026-11-29 | Studied proposal and presentation, collected datasets, first Steel EDA | Steel: 35,040 rows, no missing; best naive forecast = persistence (MAE ~5.4 kWh) | Explore one SKAB fault file |
| 2025-01 (Phase 1) | Full repository audit; created modular src package (config, utils, steel_data, steel_features, steel_eda, steel_forecast, steel_peak_alerts, skab_data, skab_eda, skab_anomaly, run_phase1); 39-test suite | All 5 pipeline steps complete in 40 s. 39/39 tests pass. See results below. | Phase 2: FastAPI endpoints, prototype adapter |

## Phase 1 Results (actual measured)

### Steel Energy Forecasting

Split: Train 2018-01-08 → 2018-09-15 (24,057 rows) | Val 2018-09-15 → 2018-11-08 (5,155 rows) | Test 2018-11-08 → 2019-01-01 (5,156 rows)

| Model | MAE (kWh) | RMSE (kWh) | MAPE (%) |
|---|---|---|---|
| Persistence (t-1) | 4.9954 | 11.6387 | 19.29 |
| Seasonal naive (t-96) | 14.6174 | 26.9966 | 137.78 |
| **XGBoost** | **3.9423** | **8.0178** | **20.21** |

XGBoost best iteration: 143. Beats persistence baseline by 21% MAE, 31% RMSE.

### Peak Alert Thresholds (from training P95 = 408.6 kW)

| Level | Threshold |
|---|---|
| LOW | >= 408.6 kW |
| MEDIUM | >= 449.5 kW |
| HIGH | >= 510.8 kW |
| CRITICAL | >= 572.1 kW |

### SKAB Anomaly Detection (mean across 34 labelled files)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Z-score (3-sigma) | 0.679 | 0.771 | 0.712 |
| Isolation Forest | 0.700 | 0.609 | 0.630 |

Z-score achieves higher mean F1 on this dataset due to its higher recall; Isolation Forest is more precise.
Both detectors struggle on files where the anomaly is subtle (other/2, other/13).
