"""
forecasting.py  –  /api/v1/forecast and /api/v1/peak-alerts endpoints.
"""
from __future__ import annotations
import os, sys
_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from fastapi import APIRouter, Depends, HTTPException
import numpy as np
import pandas as pd

from api.schemas import (
    ForecastRequest, ForecastResponse,
    PeakAlertsRequest, PeakAlertsResponse, AlertItem,
)
from api.dependencies import get_xgb_steel
from steel_features import build_features, LAG_STEPS
from steel_data import load_steel
from steel_peak_alerts import classify_severity, build_explanation
from config import STEEL_INTERVAL_HOURS, STEEL_PEAK_PERCENTILE

router = APIRouter(prefix="/api/v1", tags=["Forecasting"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _readings_to_df(readings) -> pd.DataFrame:
    """Convert a list of SensorReading objects to a DataFrame indexed by timestamp."""
    rows = [r.model_dump() for r in readings]
    df   = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").set_index("timestamp")
    return df


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/forecast", response_model=ForecastResponse,
             summary="Forecast energy consumption (XGBoost)")
def forecast_energy(req: ForecastRequest, models=Depends(get_xgb_steel)):
    """
    Predict 15-minute energy consumption for the next step(s) after the
    provided reading history.

    Requires at least 700 consecutive 15-minute readings (the longest lag
    feature is 672 steps = 7 days).  Predictions are made for every row
    after the warm-up window.

    The model was trained on the Steel Industry 2018 dataset.
    Do not apply it to fundamentally different facilities without revalidation.
    """
    model, metadata = models
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Forecasting model not loaded. Run src/steel_forecast.py to train it first.",
        )

    warnings = []
    df = _readings_to_df(req.readings)

    if "kwh" not in df.columns or df["kwh"].isna().all():
        raise HTTPException(status_code=422, detail="'kwh' column is missing or all NaN.")

    # Fill required columns with defaults so build_features doesn't crash
    defaults = {
        "kvarh_lag": 0.0, "kvarh_lead": 0.0, "co2_t": 0.0,
        "pf_lag": 80.0, "pf_lead": 80.0, "nsm": 0,
        "week_status": "Weekday", "day_name": "Monday", "load_type": "Medium_Load",
    }
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val

    # Derive helper columns that load_steel normally adds
    df["kw"]         = df["kwh"] / STEEL_INTERVAL_HOURS
    df["kvar_lag"]   = df.get("kvarh_lag", pd.Series(0.0, index=df.index)) / STEEL_INTERVAL_HOURS
    df["hour"]       = df.index.hour
    df["month"]      = df.index.month
    df["dow"]        = df.index.day_of_week
    df["week"]       = df.index.isocalendar().week.astype(int)
    df["is_weekend"] = df.index.day_of_week >= 5
    df["slot"]       = df["week_status"].astype(str) + "_" + df.index.strftime("%H:%M")

    try:
        X, y = build_features(df)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Feature engineering failed: {e}")

    if len(X) == 0:
        raise HTTPException(
            status_code=422,
            detail=f"Not enough data after lag warm-up. Need at least {max(LAG_STEPS)+1} readings.",
        )

    # Validate feature compatibility
    if metadata and metadata.feature_names:
        expected = metadata.feature_names
        # Align columns: add zeros for missing, drop extras
        for col in expected:
            if col not in X.columns:
                X[col] = 0.0
                warnings.append(f"Feature '{col}' was absent and filled with 0.")
        X = X[expected]

    preds = model.predict(X.values)

    forecasts = [
        {"timestamp": str(ts), "predicted_kwh": round(float(p), 4)}
        for ts, p in zip(X.index, preds)
    ]

    return ForecastResponse(
        n_input_rows=len(req.readings),
        n_forecast_rows=len(forecasts),
        forecasts=forecasts,
        model_name=metadata.model_name if metadata else "xgboost_steel_energy",
        model_best_iteration=metadata.hyperparameters.get("n_estimators") if metadata else None,
        warnings=warnings,
    )


@router.post("/peak-alerts", response_model=PeakAlertsResponse,
             summary="Detect peak load events and assign alert severity")
def peak_alerts(req: PeakAlertsRequest):
    """
    Classify each reading's demand into NORMAL / LOW / MEDIUM / HIGH / CRITICAL.

    If `baseline_kwh` is not provided, the P{peak_percentile} of the input
    readings is used as the threshold (advisory — for production use a
    training-data baseline is preferred).
    """
    warnings: list[str] = []
    rows = [r.model_dump() for r in req.readings]
    df   = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").set_index("timestamp")

    if "kwh" not in df.columns or df["kwh"].isna().all():
        raise HTTPException(status_code=422, detail="'kwh' column required.")

    df["kw"] = df["kwh"] / STEEL_INTERVAL_HOURS

    if req.baseline_kwh is not None:
        baseline_kw = req.baseline_kwh / STEEL_INTERVAL_HOURS
        warnings.append("Baseline kW derived from provided baseline_kwh.")
    else:
        baseline_kw = float(np.percentile(df["kw"].dropna(), req.peak_percentile))
        warnings.append(
            f"Baseline P{req.peak_percentile} computed from input data ({baseline_kw:.1f} kW). "
            "For production use, provide a pre-computed training-data baseline."
        )

    df["severity"] = df["kw"].apply(lambda x: classify_severity(x, baseline_kw))
    alert_df = df[df["severity"] != "NORMAL"].copy()

    # Build hourly means for explanations
    df["hour"] = df.index.hour
    hourly_means = df.groupby("hour")["kw"].mean()

    # Populate fields needed by build_explanation
    for col in ("load_type", "day_name"):
        if col not in df.columns:
            df[col] = "unknown"

    alert_df["hour"]      = alert_df.index.hour
    alert_df["load_type"] = df.get("load_type", pd.Series("unknown", index=df.index)).reindex(alert_df.index).fillna("unknown")
    alert_df["day_name"]  = df.get("day_name",  pd.Series("unknown", index=df.index)).reindex(alert_df.index).fillna("unknown")
    alert_df["ratio"]     = alert_df["kw"] / baseline_kw
    alert_df["kw"]        = alert_df["kw"]
    alert_df["baseline_p95"] = baseline_kw

    alerts = []
    for ts, row in alert_df.head(100).iterrows():
        expl = build_explanation(row, baseline_kw, hourly_means)
        alerts.append(AlertItem(
            timestamp=str(ts),
            kw=round(float(row["kw"]), 2),
            kwh=round(float(row.get("kwh", row["kw"] * STEEL_INTERVAL_HOURS)), 4),
            severity=row["severity"],
            ratio=round(float(row["ratio"]), 3),
            load_type=str(row.get("load_type", "")),
            explanation=expl,
        ))

    sev_counts = alert_df["severity"].value_counts().to_dict()

    return PeakAlertsResponse(
        n_readings=len(df),
        baseline_kw=round(baseline_kw, 2),
        n_alerts=len(alert_df),
        severity_counts=sev_counts,
        alerts=alerts,
    )
