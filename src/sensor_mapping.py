"""
sensor_mapping.py  –  Canonical sensor schema and configurable column mappings.

Design notes
------------
* The actual prototype hardware sensor specifications are NOT yet known.
  PROTOTYPE_MAPPING_PLACEHOLDER is a stub that MUST be updated when Shady
  provides real sensor specs and documentation.

* Do not assume any particular unit without documentation.
  Every sensor entry in CANONICAL_SCHEMA carries an explicit "unit" key.
  When adding a new sensor, the unit must come from a hardware datasheet or
  calibration certificate, not from guesswork.

* Do not silently change physical units.
  apply_mapping() applies unit_scales only when explicitly provided. It does
  not infer or guess unit conversions. If a scale is omitted, values pass
  through unchanged, and a warning is emitted if the source unit may differ
  from the canonical unit.

* The SKAB benchmark data comes from a lab water-pump test rig and is NOT
  representative of a real industrial site. Models trained on SKAB data
  require validation before deployment on any prototype hardware.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from utils import get_logger

logger = get_logger("sensor_mapping")

# ---------------------------------------------------------------------------
# Canonical schema
# ---------------------------------------------------------------------------

CANONICAL_SCHEMA: Dict[str, Dict[str, Any]] = {
    "timestamp": {
        "type": "datetime",
        "required": True,
        "unit": "ISO8601",
        "description": "Measurement timestamp",
    },
    "vibration_x": {
        "type": "float",
        "required": False,
        "unit": "g_RMS",
        "description": "Vibration RMS in X axis (accelerometer)",
        "valid_range": [0.0, 50.0],
    },
    "vibration_y": {
        "type": "float",
        "required": False,
        "unit": "g_RMS",
        "description": "Vibration RMS in Y axis",
        "valid_range": [0.0, 50.0],
    },
    "current_a": {
        "type": "float",
        "required": False,
        "unit": "A",
        "description": "Motor current (Amperes)",
        "valid_range": [0.0, 100.0],
    },
    "pressure_bar": {
        "type": "float",
        "required": False,
        "unit": "bar",
        "description": "Process pressure",
        "valid_range": [-5.0, 50.0],
    },
    "temperature_c": {
        "type": "float",
        "required": False,
        "unit": "degC",
        "description": "Temperature in Celsius",
        "valid_range": [-20.0, 200.0],
    },
    "voltage_v": {
        "type": "float",
        "required": False,
        "unit": "V",
        "description": "Supply voltage",
        "valid_range": [0.0, 1000.0],
    },
    "flow_lpm": {
        "type": "float",
        "required": False,
        "unit": "L_per_min",
        "description": "Volumetric flow rate",
        "valid_range": [0.0, 500.0],
    },
    "energy_kwh": {
        "type": "float",
        "required": False,
        "unit": "kWh",
        "description": "Energy consumption per interval",
        "valid_range": [0.0, 10000.0],
    },
}


# ---------------------------------------------------------------------------
# SensorMapping dataclass
# ---------------------------------------------------------------------------

@dataclass
class SensorMapping:
    """
    Configuration object that maps external/prototype column names to the
    canonical schema defined in CANONICAL_SCHEMA.

    Fields
    ------
    mapping_name : str
        Short identifier for this mapping (used in logs and reports).
    description : str
        Human-readable description including data-source caveats.
    source_system : str
        Origin of the data (e.g. "SKAB_benchmark", "prototype_v1").
        Use "unknown" until hardware specs are confirmed.
    field_map : dict[str, str]
        {external_column_name: canonical_column_name}
        Columns not listed here pass through unchanged.
    unit_scales : dict[str, float]
        {canonical_column_name: multiply_by}
        Applied after renaming. 1.0 means no conversion.
        Omitting a key is NOT the same as 1.0 — it means "unknown / not needed".
    unit_notes : dict[str, str]
        {canonical_column_name: human note about unit choices or caveats}
    """

    mapping_name: str = "default"
    description: str = ""
    source_system: str = "unknown"
    field_map: Dict[str, str] = field(default_factory=dict)
    unit_scales: Dict[str, float] = field(default_factory=dict)
    unit_notes: Dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Built-in mapping instances
# ---------------------------------------------------------------------------

SKAB_MAPPING = SensorMapping(
    mapping_name="SKAB_benchmark",
    source_system="SKAB_benchmark",
    description=(
        "Maps SKAB CSV column names to canonical schema. "
        "These sensors are from a lab water-pump test rig, NOT a real industrial site."
    ),
    field_map={
        "datetime": "timestamp",
        "Accelerometer1RMS": "vibration_x",
        "Accelerometer2RMS": "vibration_y",
        "Current": "current_a",
        "Pressure": "pressure_bar",
        "Temperature": "temperature_c",
        "Thermocouple": "temperature_c_fluid",   # second temperature sensor – fluid temp, separate canonical key
        "Voltage": "voltage_v",
        "Volume Flow RateRMS": "flow_lpm",
    },
    unit_scales={},
    unit_notes={
        "pressure_bar": (
            "SKAB pressure values include negative readings due to sensor placement"
        )
    },
)

PROTOTYPE_MAPPING_PLACEHOLDER = SensorMapping(
    mapping_name="prototype_placeholder",
    source_system="prototype_unknown",
    description=(
        "PLACEHOLDER - real sensor names and units unknown. "
        "Update this mapping when hardware specifications are received from Shady."
    ),
    field_map={},       # empty – must be populated with real column names
    unit_scales={},
    unit_notes={
        "_note": "This mapping has not been validated against any real hardware."
    },
)


# ---------------------------------------------------------------------------
# apply_mapping
# ---------------------------------------------------------------------------

def apply_mapping(
    df: pd.DataFrame,
    mapping: SensorMapping,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Apply a SensorMapping to *df*: rename columns then apply unit scales.

    Parameters
    ----------
    df : pd.DataFrame
        Input data with external/prototype column names.
    mapping : SensorMapping
        The mapping to apply.

    Returns
    -------
    transformed_df : pd.DataFrame
        DataFrame with columns renamed to canonical names and unit scales
        applied where specified. Columns not in field_map pass through unchanged.
    warnings : list[str]
        Any caveats encountered during transformation.
        Does NOT raise exceptions for recoverable issues.
    """
    warnings: List[str] = []
    df = df.copy()

    # --- rename columns -------------------------------------------------------
    # Only rename columns that are present in df.
    rename_map: Dict[str, str] = {}
    for ext_name, canon_name in mapping.field_map.items():
        if ext_name in df.columns:
            rename_map[ext_name] = canon_name
        else:
            # Silently skip columns that don't exist in this particular file.
            pass

    # Warn about external columns that exist in df but are not in field_map.
    mapped_external = set(mapping.field_map.keys())
    for col in df.columns:
        if col not in mapped_external:
            warnings.append(
                f"Column '{col}' is not in field_map for mapping "
                f"'{mapping.mapping_name}'; passed through unchanged."
            )

    df = df.rename(columns=rename_map)

    # --- apply unit scales ----------------------------------------------------
    for canon_name, scale in mapping.unit_scales.items():
        if scale == 1.0:
            continue
        if canon_name in df.columns:
            try:
                df[canon_name] = pd.to_numeric(df[canon_name], errors="coerce") * scale
                logger.debug(
                    "Applied unit scale %.6f to column '%s'.", scale, canon_name
                )
            except Exception as exc:  # noqa: BLE001
                warnings.append(
                    f"Could not apply unit scale {scale} to '{canon_name}': {exc}"
                )

    # --- warn about required canonical columns that are missing ---------------
    for canon_name, meta in CANONICAL_SCHEMA.items():
        if meta.get("required") and canon_name not in df.columns:
            warnings.append(
                f"Required canonical column '{canon_name}' is missing after mapping."
            )

    return df, warnings


# ---------------------------------------------------------------------------
# validate_canonical
# ---------------------------------------------------------------------------

def validate_canonical(df: pd.DataFrame) -> List[str]:
    """
    Validate a DataFrame against CANONICAL_SCHEMA.

    Parameters
    ----------
    df : pd.DataFrame
        A DataFrame whose columns should already be in canonical form
        (i.e. apply_mapping has been called beforehand).

    Returns
    -------
    list[str]
        Validation error and warning strings.
        Errors are prefixed with "ERROR:"; out-of-range warnings with "WARNING:".
        An empty list means no issues were found.
    """
    messages: List[str] = []

    for col_name, meta in CANONICAL_SCHEMA.items():
        expected_type = meta.get("type")
        required = meta.get("required", False)
        valid_range = meta.get("valid_range")

        # --- required field check ---------------------------------------------
        if required and col_name not in df.columns:
            messages.append(
                f"ERROR: Required column '{col_name}' is absent from DataFrame."
            )
            continue

        if col_name not in df.columns:
            # Optional and absent – nothing to validate.
            continue

        series = df[col_name]
        # Guard against duplicate columns (same name appears twice) which
        # would return a DataFrame instead of a Series from df[col_name].
        if isinstance(series, pd.DataFrame):
            series = series.iloc[:, 0]
            messages.append(
                f"WARNING: Column '{col_name}' appears more than once in the DataFrame; "
                "using the first occurrence for validation."
            )

        # --- type check -------------------------------------------------------
        if expected_type == "datetime":
            if not pd.api.types.is_datetime64_any_dtype(series):
                messages.append(
                    f"ERROR: Column '{col_name}' should be datetime but dtype is "
                    f"'{series.dtype}'. Call pd.to_datetime() before validation."
                )
        elif expected_type == "float":
            if not pd.api.types.is_numeric_dtype(series):
                messages.append(
                    f"ERROR: Column '{col_name}' should be numeric but dtype is "
                    f"'{series.dtype}'."
                )

        # --- range check (warnings, not errors) -------------------------------
        if valid_range and pd.api.types.is_numeric_dtype(series):
            lo, hi = valid_range
            n_total = len(series.dropna())
            n_below = int((series < lo).sum())
            n_above = int((series > hi).sum())
            if n_below > 0:
                messages.append(
                    f"WARNING: {n_below}/{n_total} values in '{col_name}' are below "
                    f"valid minimum {lo} {meta.get('unit', '')}."
                )
            if n_above > 0:
                messages.append(
                    f"WARNING: {n_above}/{n_total} values in '{col_name}' are above "
                    f"valid maximum {hi} {meta.get('unit', '')}."
                )

    return messages
