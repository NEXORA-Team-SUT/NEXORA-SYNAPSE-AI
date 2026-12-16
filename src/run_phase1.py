"""
run_phase1.py  –  NEXORA SYNAPSE Phase 1 master runner.

Runs the full pipeline in order:
  1. Steel EDA
  2. Steel Forecasting (baselines + XGBoost)
  3. Steel Peak-Load Alerts
  4. SKAB EDA
  5. SKAB Anomaly Detection (z-score + Isolation Forest)

Then writes docs/MODEL_EVALUATION.md with the actual measured results.

Usage
-----
    cd <project_root>
    python src/run_phase1.py
"""

import logging
import os
import sys
import traceback
from datetime import datetime

# Force UTF-8 output on Windows so Unicode characters in log messages do not
# crash the logger.  Must happen before any other import that sets up logging.
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Add src to path so relative imports work when run from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from utils import get_logger, section, ensure_dir
from config import DOCS_DIR, REPORTS_DIR

logger = get_logger("run_phase1", level=logging.INFO)

STEPS = [
    ("Steel EDA",          "steel_eda",        "run_eda"),
    ("Steel Forecasting",  "steel_forecast",   "run_forecasting"),
    ("Steel Peak Alerts",  "steel_peak_alerts","run_peak_alerts"),
    ("SKAB EDA",           "skab_eda",         "run_eda"),
    ("SKAB Anomaly Det.",  "skab_anomaly",     "run_anomaly_detection"),
]


def run_all() -> dict:
    results = {}
    errors  = {}

    for step_name, module_name, func_name in STEPS:
        section(f"STEP: {step_name}")
        try:
            import importlib
            mod  = importlib.import_module(module_name)
            func = getattr(mod, func_name)
            out  = func()
            results[step_name] = out
            logger.info("[OK] %s completed.", step_name)
        except Exception as e:
            logger.error("[FAIL] %s: %s", step_name, e)
            traceback.print_exc()
            errors[step_name] = str(e)

    return results, errors


def write_model_evaluation(results: dict, errors: dict) -> None:
    """Write docs/MODEL_EVALUATION.md with actual measured results."""
    ensure_dir(DOCS_DIR)
    path = os.path.join(DOCS_DIR, "MODEL_EVALUATION.md")

    # Extract metrics from results
    forecast_results = results.get("Steel Forecasting", {})
    skab_results     = results.get("SKAB Anomaly Det.", None)

    rf_df  = forecast_results.get("results_df",  None)
    skab_df = skab_results if skab_results is not None and hasattr(skab_results, "to_markdown") else None

    forecast_table = rf_df.to_markdown() if rf_df is not None else "_Forecasting step failed or not run._"
    skab_table     = skab_df.to_markdown(index=False) if skab_df is not None else "_SKAB step failed or not run._"

    # Gather train metadata if available
    xgb_meta = ""
    if forecast_results:
        y_tr = forecast_results.get("y_train")
        y_va = forecast_results.get("y_val")
        y_te = forecast_results.get("y_test")
        if y_tr is not None:
            xgb_meta = (
                f"- Train: {y_tr.index[0].date()} → {y_tr.index[-1].date()} ({len(y_tr):,} rows)\n"
                f"- Validation: {y_va.index[0].date()} → {y_va.index[-1].date()} ({len(y_va):,} rows)\n"
                f"- Test: {y_te.index[0].date()} → {y_te.index[-1].date()} ({len(y_te):,} rows)"
            )

    errors_section = ""
    if errors:
        errors_section = "\n## Errors / Blockers\n\n"
        for step, msg in errors.items():
            errors_section += f"- **{step}**: {msg}\n"

    report = f"""# Model Evaluation – NEXORA SYNAPSE Phase 1

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}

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

{xgb_meta}

### Features Used

- Calendar: hour, day-of-week, month, ISO week, is_weekend, NSM
- Circular encodings: sin/cos of hour, day-of-week, month
- Lag features: kwh at t-1, t-2, t-3, t-4, t-8, t-12, t-96, t-192, t-672
- Rolling statistics (mean, std, max) over windows of 4, 8, 96, 672 intervals
- Lagged load-type dummies (shifted 1 step)

**No contemporaneous sensor values are used (would cause leakage in live deployment).**

### Test-Set Metrics (last ~15% of 2018 chronologically)

{forecast_table}

> MAPE is computed excluding rows where actual kWh < 0.1 (near-zero readings at night would
> produce artificially inflated percentages).  Excluded row counts are stored in
> `models/steel/xgboost_steel_energy_metadata.json`.

---

## 3. SKAB Anomaly Detection

### Protocol

- Train on first {int(100*0.4)}% of each labelled file (assumed normal).
- Evaluate on the remaining rows (which contain the labelled anomalies).
- Chronological split, no shuffling.
- Features: all 8 sensor columns (acc1, acc2, curr, pres, temp, therm, volt, flow).

### Per-file Results

{skab_table}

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

{errors_section}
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
"""

    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    logger.info("MODEL_EVALUATION.md written: %s", path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    section("NEXORA SYNAPSE – PHASE 1 FULL RUN")
    start = datetime.now()

    results, errors = run_all()

    section("WRITING EVALUATION REPORT")
    try:
        write_model_evaluation(results, errors)
    except Exception as e:
        logger.error("Failed to write MODEL_EVALUATION.md: %s", e)
        traceback.print_exc()

    elapsed = (datetime.now() - start).total_seconds()
    section(f"PHASE 1 COMPLETE  ({elapsed:.1f}s)")

    if errors:
        print(f"\n[!] {len(errors)} step(s) failed:")
        for name, msg in errors.items():
            print(f"    {name}: {msg}")
        sys.exit(1)
    else:
        print("\nAll steps completed successfully.")
        sys.exit(0)
