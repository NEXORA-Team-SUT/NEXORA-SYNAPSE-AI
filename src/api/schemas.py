"""
schemas.py  –  Pydantic request and response models for the NEXORA SYNAPSE API.

All models use Pydantic v2 syntax (model_config, field validators).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Shared / generic
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    timestamp: str


class ErrorResponse(BaseModel):
    error: str
    detail: str = ""
    status_code: int


# ---------------------------------------------------------------------------
# Sensor reading (shared by several endpoints)
# ---------------------------------------------------------------------------

class SensorReading(BaseModel):
    """One 15-min or 1-sec sensor observation."""
    timestamp: str = Field(..., description="ISO 8601 timestamp")
    # At least one of these must be provided per use-case
    kwh: Optional[float]           = Field(None, ge=0, description="Energy kWh (steel dataset format)")
    kvarh_lag: Optional[float]     = Field(None, ge=0)
    kvarh_lead: Optional[float]    = Field(None, ge=0)
    pf_lag: Optional[float]        = Field(None, ge=0, le=100)
    pf_lead: Optional[float]       = Field(None, ge=0, le=100)
    nsm: Optional[int]             = Field(None, ge=0)
    week_status: Optional[str]     = Field(None, pattern="^(Weekday|Weekend)$")
    day_name: Optional[str]        = None
    load_type: Optional[str]       = Field(None, pattern="^(Light_Load|Medium_Load|Maximum_Load)$")

    @field_validator("timestamp")
    @classmethod
    def ts_parseable(cls, v: str) -> str:
        try:
            datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError:
            raise ValueError(f"Cannot parse timestamp: {v!r}")
        return v


class SKABReading(BaseModel):
    """One SKAB-format sensor observation."""
    timestamp: str = Field(..., description="ISO 8601 timestamp")
    acc1: Optional[float]  = Field(None, ge=0, description="Accelerometer1RMS (g)")
    acc2: Optional[float]  = Field(None, ge=0, description="Accelerometer2RMS (g)")
    curr: Optional[float]  = Field(None, ge=0, description="Current (A)")
    pres: Optional[float]  = Field(None, description="Pressure (bar)")
    temp: Optional[float]  = Field(None, description="Temperature (C)")
    therm: Optional[float] = Field(None, description="Thermocouple (C)")
    volt: Optional[float]  = Field(None, description="Voltage (V)")
    flow: Optional[float]  = Field(None, ge=0, description="Flow rate (L/min)")


# ---------------------------------------------------------------------------
# Sensor validation endpoint
# ---------------------------------------------------------------------------

class ValidateSensorRequest(BaseModel):
    readings: list[dict[str, Any]] = Field(
        ..., min_length=1, max_length=10_000,
        description="List of raw sensor dictionaries"
    )
    mapping_name: str = Field(
        "auto",
        description=(
            "Sensor column mapping to apply before validation. "
            "Supported values: "
            "'skab' — SKAB benchmark lab water-pump column names; "
            "'auto' or 'prototype' — prototype hardware placeholder "
            "(field_map is empty until real sensor specs are confirmed, "
            "so all columns pass through unchanged with warnings); "
            "'prototype_placeholder' — explicit alias for 'prototype'. "
            "Any other value returns HTTP 400."
        ),
    )


class ValidateSensorResponse(BaseModel):
    valid: bool
    n_rows: int
    validation_errors: list[str]
    validation_warnings: list[str]
    mapping_applied: str
    canonical_columns: list[str]


# ---------------------------------------------------------------------------
# Diagnostics endpoint
# ---------------------------------------------------------------------------

class DiagnosticsRequest(BaseModel):
    readings: list[dict[str, Any]] = Field(..., min_length=2, max_length=10_000)
    sensor_limits: dict[str, list[float]] = Field(
        default_factory=dict,
        description="Optional per-sensor [min, max] limits, e.g. {'curr': [0, 10]}"
    )
    expected_interval_seconds: Optional[float] = Field(None, gt=0)
    frozen_window: int = Field(8, ge=2, le=100)
    spike_z_threshold: float = Field(5.0, ge=1.0, le=20.0)

    @field_validator("sensor_limits")
    @classmethod
    def validate_limits(cls, v: dict) -> dict:
        for name, limits in v.items():
            if len(limits) != 2:
                raise ValueError(f"sensor_limits[{name!r}] must be [min, max] with exactly 2 values")
            if limits[0] > limits[1]:
                raise ValueError(f"sensor_limits[{name!r}]: min ({limits[0]}) > max ({limits[1]})")
        return v


class DiagnosticIssue(BaseModel):
    sensor_name: str
    issue_type: str
    severity: str
    affected_rows: int
    affected_pct: float
    explanation: str
    recommended_action: str


class DiagnosticsResponse(BaseModel):
    n_rows: int
    n_issues: int
    summary: dict[str, Any]
    issues: list[DiagnosticIssue]


# ---------------------------------------------------------------------------
# Health score endpoint
# ---------------------------------------------------------------------------

class HealthScoreRequest(BaseModel):
    anomaly_rate: Optional[float] = Field(
        None, ge=0.0, le=1.0,
        description="Fraction of recent readings flagged as anomalous (0.0–1.0)"
    )
    n_critical_issues: int = Field(0, ge=0)
    n_high_issues: int     = Field(0, ge=0)
    n_medium_issues: int   = Field(0, ge=0)
    n_low_issues: int      = Field(0, ge=0)
    weight_sensor_quality: float = Field(0.40, gt=0, le=1)
    weight_anomaly: float        = Field(0.40, gt=0, le=1)
    weight_availability: float   = Field(0.20, gt=0, le=1)

    @model_validator(mode="after")
    def weights_sum_to_one(self) -> "HealthScoreRequest":
        total = self.weight_sensor_quality + self.weight_anomaly + self.weight_availability
        if abs(total - 1.0) > 0.01:
            raise ValueError(f"Weights must sum to 1.0, got {total:.3f}")
        return self


class HealthScoreResponse(BaseModel):
    score: float
    sensor_quality_score: float
    anomaly_score: float
    availability_score: float
    overall_explanation: str
    contributing_factors: list[dict[str, Any]]
    warnings: list[str]
    disclaimer: str = (
        "This score is a decision-support indicator only. "
        "It is not a failure probability and does not predict a failure date."
    )


# ---------------------------------------------------------------------------
# Forecasting endpoint
# ---------------------------------------------------------------------------

class ForecastRequest(BaseModel):
    readings: list[SensorReading] = Field(
        ..., min_length=700,
        description="At least 700 consecutive 15-min readings (covers longest lag: 672 steps)"
    )

    @field_validator("readings")
    @classmethod
    def check_has_kwh(cls, v: list[SensorReading]) -> list[SensorReading]:
        if not any(r.kwh is not None for r in v):
            raise ValueError("At least some readings must include the 'kwh' field")
        return v


class ForecastResponse(BaseModel):
    n_input_rows: int
    n_forecast_rows: int
    forecasts: list[dict[str, Any]]   # [{"timestamp": str, "predicted_kwh": float}]
    model_name: str
    model_best_iteration: Optional[int]
    warnings: list[str]


# ---------------------------------------------------------------------------
# Peak alerts endpoint
# ---------------------------------------------------------------------------

class PeakAlertsRequest(BaseModel):
    readings: list[SensorReading] = Field(..., min_length=10, max_length=50_000)
    peak_percentile: int = Field(95, ge=50, le=99)
    baseline_kwh: Optional[float] = Field(
        None, gt=0,
        description="Pre-computed P{percentile} kW baseline. If None, computed from input."
    )


class AlertItem(BaseModel):
    timestamp: str
    kw: float
    kwh: float
    severity: str
    ratio: float
    load_type: Optional[str]
    explanation: str


class PeakAlertsResponse(BaseModel):
    n_readings: int
    baseline_kw: float
    n_alerts: int
    severity_counts: dict[str, int]
    alerts: list[AlertItem]  # top 100 alerts


# ---------------------------------------------------------------------------
# Anomaly detection endpoint
# ---------------------------------------------------------------------------

class AnomalyRequest(BaseModel):
    readings: list[SKABReading] = Field(..., min_length=55, max_length=20_000,
                                         description="Min 55 rows needed to train detector")
    train_fraction: float = Field(
        0.40, gt=0.1, lt=0.9,
        description="Fraction of readings used to train (must be normal data)"
    )
    contamination: float = Field(0.05, gt=0.0, le=0.5)
    z_threshold: float   = Field(3.0,  ge=1.0, le=10.0)


class AnomalyItem(BaseModel):
    timestamp: str
    is_anomaly_zscore: bool
    is_anomaly_if: bool


class AnomalyResponse(BaseModel):
    n_rows: int
    n_train: int
    n_test: int
    contamination_warning: Optional[str]
    zscore_anomaly_rate: float
    if_anomaly_rate: float
    detections: list[AnomalyItem]  # test-set rows only
    warnings: list[str]


# ---------------------------------------------------------------------------
# Bill estimation endpoint
# ---------------------------------------------------------------------------

class TariffTierSchema(BaseModel):
    name: str
    rate_per_kwh: float = Field(..., ge=0)
    threshold_kwh: Optional[float] = Field(None, gt=0)


class BillEstimationRequest(BaseModel):
    total_kwh: Optional[float]        = Field(None, gt=0)
    kwh_readings: Optional[list[float]] = Field(None, min_length=1)
    currency: str = Field("UNITS", description="Currency label (caller must supply, e.g. 'EGP')")
    tariff_name: str = "unnamed"
    tariff_source: str = ""
    tiers: list[TariffTierSchema] = Field(..., min_length=1)
    fixed_charge: float = Field(0.0, ge=0)
    additional_charges: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def has_energy_input(self) -> "BillEstimationRequest":
        if self.total_kwh is None and not self.kwh_readings:
            raise ValueError("Provide either total_kwh or kwh_readings")
        return self


class BillEstimationResponse(BaseModel):
    is_estimate: bool = True
    tariff_name: str
    currency: str
    total_kwh: float
    energy_cost: float
    fixed_charge: float
    additional_charges: dict[str, float]
    total_bill: float
    tier_breakdown: list[dict[str, Any]]
    warnings: list[str]
    calculation_note: str


# ---------------------------------------------------------------------------
# CO2 estimation endpoint
# ---------------------------------------------------------------------------

class CO2EstimationRequest(BaseModel):
    total_kwh: Optional[float]          = Field(None, gt=0)
    kwh_readings: Optional[list[float]] = Field(None, min_length=1)
    factor_kg_per_kwh: float = Field(..., gt=0, description="Must be supplied by caller with verified source")
    factor_source: str       = Field(..., min_length=1)
    region: str              = Field(..., min_length=1)
    reference_year: int      = Field(..., ge=1990)

    @model_validator(mode="after")
    def has_energy_input(self) -> "CO2EstimationRequest":
        if self.total_kwh is None and not self.kwh_readings:
            raise ValueError("Provide either total_kwh or kwh_readings")
        return self


class CO2EstimationResponse(BaseModel):
    is_estimate: bool = True
    total_kwh: float
    factor_kg_per_kwh: float
    factor_source: str
    region: str
    reference_year: int
    total_co2_kg: float
    total_co2_tonnes: float
    warnings: list[str]
    calculation_note: str


# ---------------------------------------------------------------------------
# Models info endpoint
# ---------------------------------------------------------------------------

class ModelInfo(BaseModel):
    model_name: str
    model_class: str
    task: str
    dataset: str
    saved_at: str
    n_features: Optional[int]
    test_metrics: dict[str, Any]
    metadata_available: bool


class ModelsResponse(BaseModel):
    steel_models: list[ModelInfo]
    skab_models: list[ModelInfo]
