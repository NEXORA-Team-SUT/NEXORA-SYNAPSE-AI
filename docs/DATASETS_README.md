# NEXORA / SYNAPSE - Datasets Used in the AI Part

Project I, 2026/2027. Supervisor: Dr. Mohamed A. Saleh.
AI part prepared by: Mohamed Adel Mohamed (240102841).

Rule from the proposal: each dataset keeps its own equipment, variables, sampling rate, labels,
source and licence. The datasets are NOT merged, and none of them is presented as a measurement
of our own pump testbed.

## 1. Steel Industry Energy Consumption  (folder: 01_energy_steel)

| Item | Detail |
|---|---|
| File | Steel_industry_data.csv |
| Source | UCI Machine Learning Repository, dataset 851 (Sathishkumar, Shin, Cho, 2021), doi: 10.24432/C52G8C |
| Size | 35,040 rows, 11 columns, every 15 minutes, 2018-01-01 to 2018-12-31 |
| Content | Usage_kWh, lagging/leading reactive power, lagging/leading power factor, CO2(tCO2), NSM (seconds from midnight), WeekStatus, Day_of_week, Load_Type |
| Used for | Energy forecasting, peak alerts, baseline comparison, cost and CO2 estimation, weekly reports |
| Licence | Check the licence shown on the UCI dataset page before redistribution |

Known points found during our checks:
- The 00:00 reading carries the date of the previous day (365 rows). We move it to the next day.
- CO2 is rounded to 0.01 tCO2 and is almost proportional to kWh. It is not used as a model input.
- Load_Type does not always match consumption (1,530 Light_Load rows above 30 kWh). It is not used as ground truth.
- One steel plant, one year, electrical data only. No mechanical sensors and no fault labels.

## 2. SKAB - Skoltech Anomaly Benchmark  (folder: 02_machine_health_skab)

| Item | Detail |
|---|---|
| Source | Katser and Kozitsin, SKAB, Kaggle, doi: 10.34740/KAGGLE/DSV/1693952 ; https://github.com/waico/SKAB |
| Licence | GPL v3.0 (copy included: LICENSE_SKAB_GPLv3.txt) |
| Size | 35 CSV files, separator ";" , about 1 row per second |
| Testbed | Water-circulation pump loop (a small pump test rig) |

Folders:
| Folder | Files | Rows | Meaning |
|---|---|---|---|
| anomaly-free | 1 | 9,405 | Normal operation only |
| valve1 | 16 | 18,160 | Valve closed at the pump inlet |
| valve2 | 4 | 4,312 | Valve closed at the pump outlet |
| other | 14 | 14,929 | Leaks, water addition, rotor imbalance (5 types), cavitation, hot water |

Columns: datetime, Accelerometer1RMS and Accelerometer2RMS (vibration, g), Current (A),
Pressure (bar, after the pump), Temperature (motor body, deg C), Thermocouple (fluid temperature, deg C),
Voltage (V), Volume Flow RateRMS (L/min). Fault files also have `anomaly` (0/1) and `changepoint` (0/1).

Used for: anomaly detection (Isolation Forest vs simple baselines), sensor-fault rules, health score, explainability.

Known points found during our checks:
- The operating regime of anomaly-free.csv (flow about 125, current about 2.4 A) is close to the `other` files
  but NOT to valve1/valve2 (flow about 32, current about 1.0 A). For valve files the model is trained on the
  normal first part of each file (about 560 rows) and tested on the rest of the same file.
- Timestamps are 1 second apart with some 2-second gaps. Pressure is quantised (repeated values), so it
  must not be flagged as "stuck" by a simple rule.

## 3. Not included (pending)
- Data from our own pump testbed (hardware and permissions pending).
- CWRU Bearing Data (optional, only if needed later).
