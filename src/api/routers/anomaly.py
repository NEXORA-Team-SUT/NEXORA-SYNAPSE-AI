"""
anomaly.py  –  /api/v1/anomaly-detection endpoint.
"""
from __future__ import annotations
import os, sys
_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from fastapi import APIRouter, HTTPException
import pandas as pd
import numpy as np

from api.schemas import AnomalyRequest, AnomalyResponse, AnomalyItem
from skab_anomaly import (
    fit_zscore_baseline, predict_zscore,
    train_isolation_forest, predict_isolation_forest,
)
from skab_data import SENSOR_COLS
from config import MAX_TRAIN_CONTAMINATION_PCT

router = APIRouter(prefix="/api/v1", tags=["Anomaly Detection"])


@router.post("/anomaly-detection", response_model=AnomalyResponse,
             summary="Detect anomalies using z-score and Isolation Forest")
def detect_anomalies(req: AnomalyRequest):
    """
    Run both the z-score (per-sensor) and Isolation Forest detectors on the
    provided SKAB-format sensor readings.

    The first `train_fraction` of rows is used for training (should be normal).
    Evaluation is reported on the remaining rows.

    **Important:** Anomaly detection is advisory. A flagged reading does NOT
    confirm a machine failure.  Corroborate with other evidence.
    """
    rows = [r.model_dump() for r in req.readings]
    df   = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").set_index("timestamp")

    # Fill missing sensor columns with NaN (not 0 — 0 could bias detectors)
    for col in SENSOR_COLS:
        if col not in df.columns:
            df[col] = np.nan

    # Drop rows where ALL sensor cols are NaN
    sensor_df = df[SENSOR_COLS].dropna(how="all")
    if len(sensor_df) < 20:
        raise HTTPException(
            status_code=422,
            detail="Too few valid sensor readings after dropping all-NaN rows.",
        )

    n_total = len(sensor_df)
    n_train = max(50, int(n_total * req.train_fraction))
    n_test  = n_total - n_train

    if n_test == 0:
        raise HTTPException(status_code=422, detail="train_fraction too large; no test rows remain.")

    train_df = sensor_df.iloc[:n_train]
    test_df  = sensor_df.iloc[n_train:]

    warnings:    list[str] = []
    contam_warn: str | None = None

    # Contamination check (uses anomaly labels if present in input)
    if "anomaly" in df.columns:
        train_labels = df["anomaly"].iloc[:n_train]
        train_anom_rate = float(train_labels.mean())
        if train_anom_rate > 0.50:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Training portion anomaly rate is {train_anom_rate:.1%} (> 50%). "
                    "The training segment must be predominantly normal data. "
                    "Increase train_fraction or use a different data window."
                ),
            )
        if train_anom_rate > MAX_TRAIN_CONTAMINATION_PCT:
            contam_warn = (
                f"Training portion contains {train_anom_rate:.1%} anomaly labels "
                f"(threshold: {MAX_TRAIN_CONTAMINATION_PCT:.0%}). "
                "Detector performance may be reduced."
            )
            warnings.append(contam_warn)

    # Train detectors
    try:
        z_params         = fit_zscore_baseline(train_df)
        z_preds          = predict_zscore(test_df, z_params, threshold=req.z_threshold)
        if_model, scaler = train_isolation_forest(train_df, contamination=req.contamination)
        if_preds         = predict_isolation_forest(test_df, if_model, scaler)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detector training/inference failed: {e}")

    z_rate  = float(z_preds.mean())
    if_rate = float(if_preds.mean())

    detections = [
        AnomalyItem(
            timestamp=str(ts),
            is_anomaly_zscore=bool(z),
            is_anomaly_if=bool(i),
        )
        for ts, z, i in zip(test_df.index, z_preds, if_preds)
    ]

    return AnomalyResponse(
        n_rows=n_total,
        n_train=n_train,
        n_test=n_test,
        contamination_warning=contam_warn,
        zscore_anomaly_rate=round(z_rate, 4),
        if_anomaly_rate=round(if_rate, 4),
        detections=detections,
        warnings=warnings,
    )
