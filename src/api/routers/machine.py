"""
machine.py  –  /api/v1/health-score endpoint.
"""
from __future__ import annotations
import os, sys
_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from fastapi import APIRouter, HTTPException
from api.schemas import HealthScoreRequest, HealthScoreResponse
from health_score import HealthScoreConfig, compute_health_score
from sensor_diagnostics import DiagnosticResult

router = APIRouter(prefix="/api/v1", tags=["Machine Health"])


@router.post("/health-score", response_model=HealthScoreResponse,
             summary="Compute machine health score (0-100)")
def get_health_score(req: HealthScoreRequest):
    """
    Compute a composite machine health score (0–100, higher = healthier).

    The score combines:
    - Sensor data quality (from diagnostic issue counts).
    - Anomaly indicator (from recent anomaly rate).
    - Data availability (penalises missing inputs).

    **Important:** This score is a decision-support indicator only.
    It is NOT a failure probability and does NOT predict a failure date.
    """
    cfg = HealthScoreConfig(
        weight_sensor_quality=req.weight_sensor_quality,
        weight_anomaly=req.weight_anomaly,
        weight_availability=req.weight_availability,
    )

    # Reconstruct synthetic DiagnosticResult list from summary counts
    diagnostics: list[DiagnosticResult] = []
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).isoformat()

    def _add(severity: str, count: int) -> None:
        for _ in range(count):
            diagnostics.append(DiagnosticResult(
                sensor_name="__summary__",
                issue_type="summary_input",
                severity=severity,
                affected_rows=0,
                affected_pct=0.0,
                detected_at=now,
                explanation=f"Provided via API summary count ({severity})",
                recommended_action="",
            ))

    _add("CRITICAL", req.n_critical_issues)
    _add("HIGH",     req.n_high_issues)
    _add("MEDIUM",   req.n_medium_issues)
    _add("LOW",      req.n_low_issues)

    available = {
        "diagnostics": True,          # counts were explicitly provided
        "anomaly_rate": req.anomaly_rate is not None,
    }

    try:
        result = compute_health_score(
            diagnostics=diagnostics or None,
            anomaly_rate=req.anomaly_rate,
            config=cfg,
            available_indicators=available,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return HealthScoreResponse(
        score=result.score,
        sensor_quality_score=result.sensor_quality_score,
        anomaly_score=result.anomaly_score,
        availability_score=result.availability_score,
        overall_explanation=result.overall_explanation,
        contributing_factors=result.contributing_factors,
        warnings=result.warnings,
    )
