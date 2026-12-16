"""
sensors.py  –  /api/v1/sensors/validate and /api/v1/diagnostics endpoints.
"""
from __future__ import annotations
import os, sys
_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from fastapi import APIRouter, HTTPException
import pandas as pd

from api.schemas import (
    ValidateSensorRequest, ValidateSensorResponse,
    DiagnosticsRequest, DiagnosticsResponse, DiagnosticIssue,
)
from sensor_diagnostics import run_diagnostics, SensorDiagnosticsConfig, summarize_diagnostics
from prototype_adapter import load_from_dict
from sensor_mapping import SKAB_MAPPING, PROTOTYPE_MAPPING_PLACEHOLDER, SensorMapping

router = APIRouter(prefix="/api/v1", tags=["Sensors"])

# Mapping names that are accepted by this API version.
_KNOWN_MAPPINGS = {"skab", "auto", "prototype", "prototype_placeholder"}


def _resolve_mapping(name: str) -> SensorMapping:
    """
    Resolve a mapping name to a SensorMapping instance.

    Supported values
    ----------------
    "skab"                 -> SKAB_MAPPING  (SKAB benchmark lab water-pump data)
    "auto"                 -> PROTOTYPE_MAPPING_PLACEHOLDER  (no hardware specs yet)
    "prototype"            -> PROTOTYPE_MAPPING_PLACEHOLDER
    "prototype_placeholder"-> PROTOTYPE_MAPPING_PLACEHOLDER

    Any other value raises HTTP 400.
    """
    if name == "skab":
        return SKAB_MAPPING
    if name in ("auto", "prototype", "prototype_placeholder"):
        return PROTOTYPE_MAPPING_PLACEHOLDER
    raise HTTPException(
        status_code=400,
        detail=(
            f"Unknown mapping_name {name!r}. "
            f"Supported values: {sorted(_KNOWN_MAPPINGS)}."
        ),
    )


@router.post("/sensors/validate", response_model=ValidateSensorResponse,
             summary="Validate raw sensor data against the canonical schema")
def validate_sensors(req: ValidateSensorRequest):
    """
    Apply a sensor mapping and validate the resulting DataFrame against the
    canonical schema.  Returns validation errors and warnings without modifying
    any data.
    """
    mapping = _resolve_mapping(req.mapping_name)
    result  = load_from_dict(req.readings, mapping)

    return ValidateSensorResponse(
        valid=result.success and len(result.validation_errors) == 0,
        n_rows=result.n_rows,
        validation_errors=result.validation_errors,
        validation_warnings=result.validation_warnings,
        mapping_applied=result.mapping_applied,
        canonical_columns=result.canonical_columns,
    )


@router.post("/diagnostics", response_model=DiagnosticsResponse,
             summary="Run sensor data-quality diagnostics")
def run_sensor_diagnostics(req: DiagnosticsRequest):
    """
    Detect missing values, frozen sensors, spikes, out-of-range readings,
    duplicate and irregular timestamps.

    Returns structured diagnostic findings with severity levels and
    recommended actions.  Does NOT perform anomaly detection.
    """
    try:
        df = pd.DataFrame(req.readings)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not build DataFrame: {e}")

    # Convert sensor_limits from list pairs to tuples
    limits = {k: (v[0], v[1]) for k, v in req.sensor_limits.items()}

    cfg = SensorDiagnosticsConfig(
        sensor_limits=limits,
        frozen_window=req.frozen_window,
        spike_z_threshold=req.spike_z_threshold,
        expected_interval_seconds=req.expected_interval_seconds,
    )

    # Determine timestamp column
    ts_col = None
    for cand in ("timestamp", "datetime", "time", "date"):
        if cand in df.columns:
            ts_col = cand
            break

    try:
        results = run_diagnostics(df, cfg, timestamp_col=ts_col)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Diagnostics failed: {e}")

    summary = summarize_diagnostics(results)
    issues  = [
        DiagnosticIssue(
            sensor_name=r.sensor_name,
            issue_type=r.issue_type,
            severity=r.severity,
            affected_rows=r.affected_rows,
            affected_pct=r.affected_pct,
            explanation=r.explanation,
            recommended_action=r.recommended_action,
        )
        for r in results
    ]

    return DiagnosticsResponse(
        n_rows=len(df),
        n_issues=len(results),
        summary=summary,
        issues=issues,
    )
