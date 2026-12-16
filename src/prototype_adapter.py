"""
prototype_adapter.py  –  Ingest sensor data and return a canonical DataFrame.

DISCLAIMER
----------
The Steel Industry dataset and SKAB benchmark pipelines are SEPARATE from this
adapter. Models trained on those datasets are NOT expected to work directly on
prototype sensor data without schema validation, unit verification, calibration,
and possible retraining. This adapter is a data-ingestion bridge only.

It accepts sensor readings from CSV files, JSON files / strings, or Python
dict / list-of-dicts payloads, applies a SensorMapping (column renaming and
unit scaling), validates the result against the canonical schema, and returns
an AdapterResult with the transformed DataFrame plus any warnings or errors.

Usage example
-------------
    from prototype_adapter import load_from_csv, load_from_dict
    from sensor_mapping import SKAB_MAPPING

    result = load_from_csv("my_data.csv", mapping=SKAB_MAPPING)
    if result.success:
        df = result.df
    else:
        print(result.validation_errors)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from sensor_mapping import (
    CANONICAL_SCHEMA,
    PROTOTYPE_MAPPING_PLACEHOLDER,
    SKAB_MAPPING,
    SensorMapping,
    apply_mapping,
    validate_canonical,
)
from utils import get_logger

logger = get_logger("prototype_adapter")


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class AdapterResult:
    """
    Container for data ingestion output.

    Fields
    ------
    success : bool
        True if loading and mapping completed without fatal errors.
    df : pd.DataFrame | None
        The canonical DataFrame, or None on failure.
    n_rows : int
        Number of rows in df (0 on failure).
    n_cols : int
        Number of columns in df (0 on failure).
    validation_errors : list[str]
        Fatal issues found during schema validation (prefixed "ERROR:").
    validation_warnings : list[str]
        Non-fatal issues found during validation or mapping (prefixed "WARNING:").
    mapping_applied : str
        The mapping_name that was used.
    source_format : str
        One of "csv", "json", "dict", or "unknown".
    original_columns : list[str]
        Column names in the raw input, before mapping.
    canonical_columns : list[str]
        Column names in df after mapping.
    timestamp_col : str
        Name of the timestamp column after mapping.
    notes : list[str]
        Informational messages (not errors or warnings).
    """

    success: bool
    df: Optional[pd.DataFrame]
    n_rows: int
    n_cols: int
    validation_errors: List[str] = field(default_factory=list)
    validation_warnings: List[str] = field(default_factory=list)
    mapping_applied: str = "unknown"
    source_format: str = "unknown"
    original_columns: List[str] = field(default_factory=list)
    canonical_columns: List[str] = field(default_factory=list)
    timestamp_col: str = "timestamp"
    notes: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Public loaders
# ---------------------------------------------------------------------------

def load_from_csv(
    filepath: str,
    mapping: SensorMapping,
    timestamp_col: str = "timestamp",
    sep: str = ",",
    encoding: str = "utf-8",
) -> AdapterResult:
    """
    Load sensor data from a CSV file, apply *mapping*, validate, and return an
    AdapterResult.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.
    mapping : SensorMapping
        Column mapping to apply after loading.
    timestamp_col : str
        Name of the timestamp column in the canonical schema (after mapping).
    sep : str
        CSV delimiter (default ",").
    encoding : str
        File encoding (default "utf-8").

    Returns
    -------
    AdapterResult
        success=False and validation_errors populated on any fatal error.
    """
    source_format = "csv"

    if not os.path.isfile(filepath):
        logger.error("CSV file not found: %s", filepath)
        return AdapterResult(
            success=False,
            df=None,
            n_rows=0,
            n_cols=0,
            validation_errors=[f"ERROR: File not found: {filepath}"],
            source_format=source_format,
            mapping_applied=mapping.mapping_name,
        )

    try:
        df_raw = pd.read_csv(filepath, sep=sep, encoding=encoding)
    except pd.errors.ParserError as exc:
        logger.error("CSV parse error in %s: %s", filepath, exc)
        return AdapterResult(
            success=False,
            df=None,
            n_rows=0,
            n_cols=0,
            validation_errors=[f"ERROR: CSV parse error: {exc}"],
            source_format=source_format,
            mapping_applied=mapping.mapping_name,
        )
    except UnicodeDecodeError as exc:
        logger.error("Encoding error reading %s: %s", filepath, exc)
        return AdapterResult(
            success=False,
            df=None,
            n_rows=0,
            n_cols=0,
            validation_errors=[
                f"ERROR: Encoding error (tried '{encoding}'): {exc}. "
                "Try encoding='latin-1' or 'utf-8-sig'."
            ],
            source_format=source_format,
            mapping_applied=mapping.mapping_name,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("Unexpected error reading CSV %s: %s", filepath, exc)
        return AdapterResult(
            success=False,
            df=None,
            n_rows=0,
            n_cols=0,
            validation_errors=[f"ERROR: Unexpected error reading CSV: {exc}"],
            source_format=source_format,
            mapping_applied=mapping.mapping_name,
        )

    logger.info(
        "Loaded CSV '%s': %d rows, %d columns.", filepath, len(df_raw), len(df_raw.columns)
    )
    return _apply_and_validate(
        df_raw, mapping, timestamp_col, source_format=source_format
    )


def load_from_json(
    filepath_or_str: str,
    mapping: SensorMapping,
    timestamp_col: str = "timestamp",
) -> AdapterResult:
    """
    Load sensor data from a JSON file or a JSON string.

    Parameters
    ----------
    filepath_or_str : str
        Either a path to a .json file OR a raw JSON string.
    mapping : SensorMapping
        Column mapping to apply after loading.
    timestamp_col : str
        Name of the timestamp column after mapping.

    Returns
    -------
    AdapterResult
    """
    source_format = "json"

    # Determine whether the argument is a file path or an inline JSON string.
    is_file = False
    if len(filepath_or_str) < 1024:
        # Only attempt os.path.isfile for short strings (long strings are
        # almost certainly not paths and would be slow to stat).
        try:
            is_file = os.path.isfile(filepath_or_str)
        except (ValueError, OSError):
            is_file = False

    df_raw: Optional[pd.DataFrame] = None
    errors: List[str] = []

    if is_file:
        # --- load from file ---------------------------------------------------
        try:
            df_raw = pd.read_json(filepath_or_str)
        except (ValueError, FileNotFoundError) as exc:
            # Fall back to manual json.loads + DataFrame
            try:
                with open(filepath_or_str, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                df_raw = pd.DataFrame(data if isinstance(data, list) else [data])
            except Exception as exc2:  # noqa: BLE001
                errors.append(f"ERROR: Could not read JSON file '{filepath_or_str}': {exc2}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"ERROR: Unexpected error reading JSON file: {exc}")
    else:
        # --- parse as inline JSON string -------------------------------------
        try:
            data = json.loads(filepath_or_str)
            df_raw = pd.DataFrame(data if isinstance(data, list) else [data])
        except json.JSONDecodeError as exc:
            errors.append(f"ERROR: JSON parse error: {exc}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"ERROR: Unexpected error parsing JSON string: {exc}")

    if errors or df_raw is None:
        return AdapterResult(
            success=False,
            df=None,
            n_rows=0,
            n_cols=0,
            validation_errors=errors or ["ERROR: df_raw is None after JSON load."],
            source_format=source_format,
            mapping_applied=mapping.mapping_name,
        )

    logger.info("Loaded JSON: %d rows, %d columns.", len(df_raw), len(df_raw.columns))
    return _apply_and_validate(
        df_raw, mapping, timestamp_col, source_format=source_format
    )


def load_from_dict(
    data: Union[Dict[str, Any], List[Dict[str, Any]]],
    mapping: SensorMapping,
    timestamp_col: str = "timestamp",
) -> AdapterResult:
    """
    Load sensor data from a Python dict or list of dicts.

    Parameters
    ----------
    data : dict or list[dict]
        A single record (dict) or multiple records (list of dicts).
    mapping : SensorMapping
        Column mapping to apply.
    timestamp_col : str
        Name of the timestamp column after mapping.

    Returns
    -------
    AdapterResult
    """
    source_format = "dict"

    try:
        if isinstance(data, dict):
            df_raw = pd.DataFrame([data])
        elif isinstance(data, list):
            df_raw = pd.DataFrame(data)
        else:
            return AdapterResult(
                success=False,
                df=None,
                n_rows=0,
                n_cols=0,
                validation_errors=[
                    f"ERROR: 'data' must be a dict or list of dicts; "
                    f"got {type(data).__name__}."
                ],
                source_format=source_format,
                mapping_applied=mapping.mapping_name,
            )
    except Exception as exc:  # noqa: BLE001
        return AdapterResult(
            success=False,
            df=None,
            n_rows=0,
            n_cols=0,
            validation_errors=[f"ERROR: Could not convert dict to DataFrame: {exc}"],
            source_format=source_format,
            mapping_applied=mapping.mapping_name,
        )

    logger.info("Loaded dict: %d rows, %d columns.", len(df_raw), len(df_raw.columns))
    return _apply_and_validate(
        df_raw, mapping, timestamp_col, source_format=source_format
    )


# ---------------------------------------------------------------------------
# Private shared helper
# ---------------------------------------------------------------------------

def _apply_and_validate(
    df: pd.DataFrame,
    mapping: SensorMapping,
    timestamp_col: str,
    source_format: str = "unknown",
) -> AdapterResult:
    """
    Apply mapping, parse timestamps, sort, validate, and build AdapterResult.

    This is the shared final stage for all three public loaders.
    """
    original_columns = list(df.columns)
    errors: List[str] = []
    warnings: List[str] = []
    notes: List[str] = []

    # --- apply mapping --------------------------------------------------------
    try:
        df, mapping_warnings = apply_mapping(df, mapping)
        warnings.extend(mapping_warnings)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"ERROR: apply_mapping failed: {exc}")
        return AdapterResult(
            success=False,
            df=None,
            n_rows=0,
            n_cols=0,
            validation_errors=errors,
            validation_warnings=warnings,
            mapping_applied=mapping.mapping_name,
            source_format=source_format,
            original_columns=original_columns,
            canonical_columns=[],
            timestamp_col=timestamp_col,
            notes=notes,
        )

    # --- parse timestamp ------------------------------------------------------
    if timestamp_col in df.columns:
        try:
            df[timestamp_col] = pd.to_datetime(df[timestamp_col])
            notes.append(f"Timestamp column '{timestamp_col}' parsed as datetime.")
        except Exception as exc:  # noqa: BLE001
            errors.append(
                f"ERROR: Could not parse timestamp column '{timestamp_col}': {exc}"
            )
    else:
        warnings.append(
            f"WARNING: Expected timestamp column '{timestamp_col}' not found in "
            "DataFrame after mapping. Data is not time-indexed."
        )

    # --- sort by timestamp (if available) ------------------------------------
    if timestamp_col in df.columns and pd.api.types.is_datetime64_any_dtype(df[timestamp_col]):
        df = df.sort_values(timestamp_col).reset_index(drop=True)
        notes.append("DataFrame sorted by timestamp.")

    # --- validate against canonical schema ------------------------------------
    validation_messages = validate_canonical(df)
    for msg in validation_messages:
        if msg.startswith("ERROR:"):
            errors.append(msg)
        else:
            warnings.append(msg)

    canonical_columns = list(df.columns)
    success = len(errors) == 0

    if not success:
        logger.warning(
            "Adapter result has %d error(s) for mapping '%s'.",
            len(errors),
            mapping.mapping_name,
        )
    else:
        logger.info(
            "Adapter OK: %d rows, %d columns, mapping '%s'.",
            len(df),
            len(df.columns),
            mapping.mapping_name,
        )

    return AdapterResult(
        success=success,
        df=df if success else None,
        n_rows=len(df) if success else 0,
        n_cols=len(df.columns) if success else 0,
        validation_errors=errors,
        validation_warnings=warnings,
        mapping_applied=mapping.mapping_name,
        source_format=source_format,
        original_columns=original_columns,
        canonical_columns=canonical_columns,
        timestamp_col=timestamp_col,
        notes=notes,
    )
