# Repository Audit – NEXORA SYNAPSE Phase 1

Audited: 2025-01

---

## 1. Repository Root

```
D:\IMPF\UNIVERSTY\level3\Project1\github\NEXORA-SYNAPSE-AI\
```

## 2. Pre-existing Structure

| Path | Status | Notes |
|------|--------|-------|
| `src/01_steel_eda.py` | Preserved as reference | 400-line monolithic EDA + baseline forecasts; no ML, no plots. Good analysis logic, hardcoded paths. |
| `src/steel_explore.py` | Preserved, not used | Short interactive exploration script (no output). |
| `src/SKAB_explore.py` | Preserved, not used | Stub with hardcoded wrong path. |
| `notebooks/practice.py` | Preserved, not used | NumPy exercises, fully commented out. |
| `docs/WORKLOG.md` | Updated | Had one entry dated 2026-11-29. |
| `docs/DATASETS_README.md` | Preserved | Accurate, well-written description of both datasets. |
| `data/raw/energy_steel/Steel_industry_data.csv` | Preserved | 35,040 rows, source dataset. |
| `data/raw/skab/` | Preserved | 35 CSV files across 4 subsets. |
| `requirements.txt` | Updated | Added missing packages. |
| `README.md` | Preserved | Brief overview. |
| `.gitignore` | Preserved | — |

## 3. External Dataset Copies

Two copies of the SKAB data exist:
- `Dataset/SKAB-master1/data/` – original dataset location.
- `data/raw/skab/` – project copy (used by all scripts).

The `Dataset/steel_industry/analysis_output/` folder contains CSV outputs from
running `01_steel_eda.py` manually.  These are superseded by the Phase 1 pipeline.

## 4. What Was Reused

- EDA logic from `01_steel_eda.py` (timestamp fix, NSM handling, z-score baseline,
  load-type analysis, peak percentile).
- Dataset documentation from `docs/DATASETS_README.md`.
- Project structure conventions (`data/raw/`, `models/`, `reports/`, `docs/`).

## 5. What Was Added

| File | Purpose |
|------|---------|
| `src/config.py` | Central paths and parameters |
| `src/utils.py` | Shared logging, metrics, I/O helpers |
| `src/steel_data.py` | Steel CSV loader + feature-engineering skeleton |
| `src/steel_features.py` | Full time-series feature engineering |
| `src/steel_eda.py` | Modular EDA with saved figures |
| `src/steel_forecast.py` | Baselines + XGBoost with early stopping |
| `src/steel_peak_alerts.py` | Peak detection with severity levels and explanations |
| `src/skab_data.py` | SKAB multi-file loader |
| `src/skab_eda.py` | SKAB EDA with figures |
| `src/skab_anomaly.py` | Z-score + Isolation Forest pipeline |
| `src/run_phase1.py` | Master runner |
| `tests/test_phase1.py` | 25+ unit and integration tests |
| `docs/PROJECT_AUDIT.md` | This file |
| `docs/MODEL_EVALUATION.md` | Evaluation results (written after training) |
| `reports/STEEL_DATA_ANALYSIS.md` | Steel EDA report |

## 6. Known Issues / Gaps at Audit Time

- `src/SKAB_explore.py` has a hardcoded path that does not match this project.
- `notebooks/practice.py` is entirely commented out (learning exercises, not pipeline code).
- `Dataset/SKAB-master1/pyproject.toml` at the top level is empty (0 bytes), which is
  harmless but indicates an incomplete extraction.
- The existing `01_steel_eda.py` saves to `./reports/steel_eda/` which maps to
  `src/reports/steel_eda/` when run from `src/`; that directory is outside the project
  output structure.  Phase 1 uses `reports/steel/` instead.

## 7. Python Environment

| Package | Version |
|---------|---------|
| Python | 3.14.2 |
| numpy | 2.4.4 |
| pandas | 3.1.1 |
| scikit-learn | 1.9.1 |
| xgboost | 3.4.1 |
| matplotlib | 3.11.2 |
| joblib | 1.6.0 |
| shap | 0.54.1 |

No conda environment file or `pyproject.toml` present in the project.
`requirements.txt` updated with pinned minimums.
