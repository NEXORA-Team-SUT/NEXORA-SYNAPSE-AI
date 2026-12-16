"""
health_score.py  –  Decision-support health score for industrial equipment.

IMPORTANT DISCLAIMER (must be communicated to all users):
-----------------------------------------------------------------
  * This score is NOT a failure probability.
  * It does NOT predict a failure date or remaining useful life.
  * It is a decision-support indicator for maintenance teams to
    prioritise inspection and maintenance activities.
  * A score of 100 does NOT guarantee that no failure will occur.
  * A score of 0 does NOT mean failure is imminent.
-----------------------------------------------------------------

The score (0–100, higher = healthier) combines three sub-scores:
  1. Sensor quality score   – derived from DiagnosticResult findings.
  2. Anomaly indicator score – derived from observed anomaly rate.
  3. Data availability score – penalises missing indicators.

Usage
-----
    from health_score import HealthScoreConfig, compute_health_score
    from sensor_diagnostics import run_diagnostics, SensorDiagnosticsConfig

    diag_cfg = SensorDiagnosticsConfig(sensor_limits={"kw": (0, 5000)})
    diagnostics = run_diagnostics(df, diag_cfg)

    cfg = HealthScoreConfig()
    result = compute_health_score(
        diagnostics=diagnostics,
        anomaly_rate=0.02,
        config=cfg,
        available_indicators={"diagnostics": True, "anomaly_rate": True},
    )
    print(result.score, result.overall_explanation)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from sensor_diagnostics import DiagnosticResult
from utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class HealthScoreConfig:
    """
    Weights and penalty parameters for :func:`compute_health_score`.

    The three weights must sum to 1.0; a ``ValueError`` is raised otherwise.
    Penalty values are deducted from the sensor-quality sub-score (clamped to 0).
    """

    weight_sensor_quality: float = 0.40
    weight_anomaly: float = 0.40
    weight_availability: float = 0.20

    # anomaly_rate >= this fraction → anomaly sub-score = 0
    anomaly_rate_full_penalty_pct: float = 20.0   # expressed as percent (e.g. 20.0 = 20 %)

    # Points deducted per diagnostic finding, by severity
    critical_diagnostic_penalty: float = 25.0
    high_diagnostic_penalty: float = 10.0
    medium_diagnostic_penalty: float = 4.0
    low_diagnostic_penalty: float = 1.0

    def __post_init__(self) -> None:
        total = self.weight_sensor_quality + self.weight_anomaly + self.weight_availability
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ValueError(
                f"HealthScoreConfig weights must sum to 1.0, got {total:.6f}. "
                f"(sensor_quality={self.weight_sensor_quality}, "
                f"anomaly={self.weight_anomaly}, "
                f"availability={self.weight_availability})"
            )


# math is needed for __post_init__; import here to keep the top-level tidy
import math  # noqa: E402  (placed after dataclass definition intentionally)


@dataclass
class HealthScoreResult:
    """Full output of :func:`compute_health_score`."""

    score: float                        # 0–100, rounded to 1 decimal
    sensor_quality_score: float
    anomaly_score: float
    availability_score: float

    # List of dicts: {"factor", "value", "weight", "contribution", "explanation"}
    contributing_factors: list[dict] = field(default_factory=list)

    overall_explanation: str = ""
    timestamp: str = ""                 # ISO-8601 UTC
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return float(np.clip(value, lo, hi))


def _iso_now() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


_SEVERITY_LABEL = {
    "CRITICAL": "CRITICAL",
    "HIGH": "HIGH",
    "MEDIUM": "MEDIUM",
    "LOW": "LOW",
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_health_score(
    diagnostics: Optional[list[DiagnosticResult]],
    anomaly_rate: Optional[float],
    config: HealthScoreConfig,
    available_indicators: dict[str, bool],
) -> HealthScoreResult:
    """
    Compute a composite health score (0–100).

    Parameters
    ----------
    diagnostics
        List of :class:`~sensor_diagnostics.DiagnosticResult` from
        :func:`~sensor_diagnostics.run_diagnostics`, or ``None`` if
        diagnostics were not run.
    anomaly_rate
        Fraction of recent readings flagged as anomalous (0.0–1.0),
        or ``None`` if anomaly detection was not run.
    config
        :class:`HealthScoreConfig` controlling weights and penalties.
    available_indicators
        Dict tracking which inputs were provided, e.g.
        ``{"diagnostics": True, "anomaly_rate": False}``.
        Only the keys ``"diagnostics"`` and ``"anomaly_rate"`` are used.

    Returns
    -------
    :class:`HealthScoreResult`
    """
    warnings: list[str] = []
    now = _iso_now()

    # ------------------------------------------------------------------
    # 1. Sensor quality score
    # ------------------------------------------------------------------
    if diagnostics is None:
        sensor_quality_score = 50.0
        warnings.append(
            "Sensor diagnostics not provided; sensor_quality_score defaulted to 50.0. "
            "Run sensor_diagnostics.run_diagnostics() for a full assessment."
        )
        sq_explanation = "Defaulted to 50 (diagnostics not available)."
    else:
        _penalty_map = {
            "CRITICAL": config.critical_diagnostic_penalty,
            "HIGH":     config.high_diagnostic_penalty,
            "MEDIUM":   config.medium_diagnostic_penalty,
            "LOW":      config.low_diagnostic_penalty,
        }
        total_penalty = sum(
            _penalty_map.get(r.severity, 0.0) for r in diagnostics
        )
        sensor_quality_score = _clamp(100.0 - total_penalty)
        n_issues = len(diagnostics)
        sq_explanation = (
            f"Started at 100; deducted {total_penalty:.1f} points across "
            f"{n_issues} diagnostic finding(s). Final: {sensor_quality_score:.1f}."
        )

    sensor_quality_score = _clamp(sensor_quality_score)

    # ------------------------------------------------------------------
    # 2. Anomaly score
    # ------------------------------------------------------------------
    full_penalty_rate = config.anomaly_rate_full_penalty_pct / 100.0  # e.g. 0.20

    if anomaly_rate is None:
        anomaly_score = 50.0
        warnings.append(
            "anomaly_rate not provided; anomaly_score defaulted to 50.0. "
            "Provide an anomaly_rate from an anomaly detector for a full assessment."
        )
        anom_explanation = "Defaulted to 50 (anomaly_rate not available)."
    else:
        if anomaly_rate < 0.0 or anomaly_rate > 1.0:
            warnings.append(
                f"anomaly_rate={anomaly_rate:.4f} is outside [0, 1]; clamping to [0, 1]."
            )
            anomaly_rate = float(np.clip(anomaly_rate, 0.0, 1.0))

        raw = 100.0 * (1.0 - anomaly_rate / full_penalty_rate) if full_penalty_rate > 0 else 0.0
        anomaly_score = _clamp(raw)
        anom_explanation = (
            f"anomaly_rate={anomaly_rate:.4f} → "
            f"score = max(0, 100 × (1 − {anomaly_rate:.4f} / {full_penalty_rate:.4f})) "
            f"= {anomaly_score:.1f}."
        )

    # ------------------------------------------------------------------
    # 3. Availability score
    # ------------------------------------------------------------------
    diag_provided = bool(available_indicators.get("diagnostics", diagnostics is not None))
    anom_provided = bool(available_indicators.get("anomaly_rate", anomaly_rate is not None))
    n_provided = int(diag_provided) + int(anom_provided)

    if n_provided == 2:
        availability_score = 100.0
        avail_explanation = "Both indicators provided."
    elif n_provided == 1:
        availability_score = 60.0
        avail_explanation = "Only one of two indicators provided (diagnostics, anomaly_rate)."
        warnings.append("Only one health indicator provided; availability_score = 60.")
    else:
        availability_score = 20.0
        avail_explanation = "Neither diagnostic nor anomaly_rate indicator was provided."
        warnings.append("No health indicators provided; availability_score = 20.")

    # ------------------------------------------------------------------
    # 4. Weighted overall score
    # ------------------------------------------------------------------
    weighted_sum = (
        sensor_quality_score * config.weight_sensor_quality
        + anomaly_score        * config.weight_anomaly
        + availability_score   * config.weight_availability
    )
    score = round(_clamp(weighted_sum), 1)

    # ------------------------------------------------------------------
    # 5. Contributing factors
    # ------------------------------------------------------------------
    contributing_factors = [
        {
            "factor": "sensor_quality",
            "value": sensor_quality_score,
            "weight": config.weight_sensor_quality,
            "contribution": round(sensor_quality_score * config.weight_sensor_quality, 2),
            "explanation": sq_explanation,
        },
        {
            "factor": "anomaly_indicator",
            "value": anomaly_score,
            "weight": config.weight_anomaly,
            "contribution": round(anomaly_score * config.weight_anomaly, 2),
            "explanation": anom_explanation,
        },
        {
            "factor": "data_availability",
            "value": availability_score,
            "weight": config.weight_availability,
            "contribution": round(availability_score * config.weight_availability, 2),
            "explanation": avail_explanation,
        },
    ]

    # ------------------------------------------------------------------
    # 6. Overall explanation
    # ------------------------------------------------------------------
    if score >= 80:
        condition = "good"
    elif score >= 60:
        condition = "moderate"
    elif score >= 40:
        condition = "poor"
    else:
        condition = "critical"

    overall_explanation = (
        f"Health score: {score}/100 ({condition} condition). "
        f"Sensor quality sub-score: {sensor_quality_score:.1f} "
        f"(weight {config.weight_sensor_quality:.0%}). "
        f"Anomaly sub-score: {anomaly_score:.1f} "
        f"(weight {config.weight_anomaly:.0%}). "
        f"Availability sub-score: {availability_score:.1f} "
        f"(weight {config.weight_availability:.0%}). "
        "REMINDER: This score is a decision-support indicator only. "
        "It is NOT a failure probability and does NOT predict a failure date."
    )

    logger.info(
        "Health score computed: %.1f  (SQ=%.1f  Anom=%.1f  Avail=%.1f)",
        score, sensor_quality_score, anomaly_score, availability_score,
    )

    return HealthScoreResult(
        score=score,
        sensor_quality_score=round(sensor_quality_score, 1),
        anomaly_score=round(anomaly_score, 1),
        availability_score=round(availability_score, 1),
        contributing_factors=contributing_factors,
        overall_explanation=overall_explanation,
        timestamp=now,
        warnings=warnings,
    )
