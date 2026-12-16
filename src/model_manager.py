"""
model_manager.py  –  Save, load, and validate trained ML model artefacts.

Design rules
------------
- Never overwrite an existing model without an explicit force=True flag.
- Metadata is stored as a human-readable JSON file alongside each .joblib.
- Validate that a loaded model's expected features match the inference input.
- Do not load arbitrary untrusted serialised files from unknown paths.
- Phase 1 artefacts are preserved; this module can read them.
"""

import json
import logging
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any

import joblib

from config import STEEL_MODELS_DIR, SKAB_MODELS_DIR, MODELS_DIR
from utils import get_logger, ensure_dir

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ModelMetadata:
    """Everything needed to identify, reproduce, and validate a saved model."""
    model_name: str
    model_class: str                     # e.g. "XGBRegressor", "IsolationForest"
    task: str                            # "forecasting", "anomaly_detection", etc.
    dataset: str                         # e.g. "steel_industry", "skab_valve1_0"
    training_date: str                   # ISO 8601
    feature_names: list[str]
    n_features: int
    train_period: list[str]              # [start, end] date strings
    val_period: list[str]
    test_period: list[str]
    train_rows: int
    val_rows: int
    test_rows: int
    test_metrics: dict[str, Any]         # {"mae": float, "rmse": float, ...}
    hyperparameters: dict[str, Any]
    model_file: str                      # basename of .joblib
    metadata_version: str = "1.0"
    notes: str = ""
    # Populated at save time
    saved_at: str = ""


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def save_model(
    model: Any,
    metadata: ModelMetadata,
    directory: str,
    force: bool = False,
) -> tuple[str, str]:
    """
    Persist *model* and *metadata* to *directory*.

    Returns (model_path, meta_path).
    Raises FileExistsError if the model file already exists and force=False.
    """
    ensure_dir(directory)
    model_path = os.path.join(directory, metadata.model_file)
    meta_path  = model_path.replace(".joblib", "_metadata.json")

    if os.path.exists(model_path) and not force:
        raise FileExistsError(
            f"Model already exists at {model_path}. "
            "Pass force=True to overwrite."
        )

    metadata.saved_at = datetime.now(timezone.utc).isoformat()
    joblib.dump(model, model_path)

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(asdict(metadata), f, indent=2, default=str)

    logger.info("Model saved    : %s", model_path)
    logger.info("Metadata saved : %s", meta_path)
    return model_path, meta_path


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def load_model(model_name: str, directory: str) -> tuple[Any, ModelMetadata | None]:
    """
    Load a joblib model and its JSON metadata from *directory*.

    Returns (model, metadata) or (model, None) if no metadata file found.
    Raises FileNotFoundError if the .joblib file does not exist.
    """
    # Accept either bare name or full path
    if os.path.isabs(model_name) and os.path.isfile(model_name):
        model_path = model_name
    else:
        # Try with and without .joblib extension
        candidate = os.path.join(directory, model_name)
        if not candidate.endswith(".joblib"):
            candidate += ".joblib"
        model_path = candidate

    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            f"Directory: {directory}"
        )

    logger.info("Loading model: %s", model_path)
    model    = joblib.load(model_path)
    metadata = _load_metadata(model_path)
    return model, metadata


def _load_metadata(model_path: str) -> ModelMetadata | None:
    """Load the companion JSON metadata file. Returns None if absent."""
    meta_path = model_path.replace(".joblib", "_metadata.json")
    if not os.path.isfile(meta_path):
        logger.warning("No metadata file found alongside %s", model_path)
        return None
    with open(meta_path, encoding="utf-8") as f:
        raw = json.load(f)
    # Convert flat dict back to ModelMetadata; fill missing keys with defaults
    defaults = {
        "task": "unknown", "dataset": "unknown",
        "training_date": "", "val_period": [], "test_period": [],
        "val_rows": 0, "test_rows": 0, "hyperparameters": {},
        "metadata_version": "1.0", "notes": "", "saved_at": "",
        "train_period": [], "train_rows": 0,
        "test_metrics": {}, "feature_names": [], "n_features": 0,
        "model_name": "unknown", "model_class": "unknown", "model_file": "",
    }
    defaults.update(raw)
    # Keep only keys that ModelMetadata actually accepts; drop unknown extras
    valid_keys = set(ModelMetadata.__dataclass_fields__.keys())
    filtered = {k: defaults[k] for k in valid_keys if k in defaults}
    try:
        return ModelMetadata(**filtered)
    except (TypeError, KeyError) as exc:
        logger.warning("Could not reconstruct ModelMetadata from %s: %s", meta_path, exc)
        return None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_compatibility(
    metadata: ModelMetadata | None,
    input_feature_names: list[str],
) -> list[str]:
    """
    Check that *input_feature_names* match the model's expected features.

    Returns a list of error strings (empty = compatible).
    """
    if metadata is None:
        return ["No metadata available; cannot validate feature compatibility."]

    errors = []
    expected = set(metadata.feature_names)
    provided = set(input_feature_names)

    missing  = expected - provided
    extra    = provided - expected

    if missing:
        errors.append(
            f"Missing {len(missing)} expected feature(s): {sorted(missing)[:10]}..."
            if len(missing) > 10 else
            f"Missing expected features: {sorted(missing)}"
        )
    if extra:
        errors.append(
            f"{len(extra)} unexpected feature(s) will be ignored: {sorted(extra)[:5]}"
        )
    if len(input_feature_names) != metadata.n_features:
        errors.append(
            f"Feature count mismatch: expected {metadata.n_features}, got {len(input_feature_names)}"
        )
    return errors


# ---------------------------------------------------------------------------
# Registry / discovery helpers
# ---------------------------------------------------------------------------

def list_models(directory: str) -> list[dict]:
    """
    Return a list of dicts describing all .joblib models in *directory*.
    Each dict has: model_file, metadata_available, model_name, task, dataset, saved_at, test_metrics.
    """
    if not os.path.isdir(directory):
        return []

    result = []
    for fname in sorted(os.listdir(directory)):
        if not fname.endswith(".joblib"):
            continue
        model_path = os.path.join(directory, fname)
        meta       = _load_metadata(model_path)
        entry = {
            "model_file":          fname,
            "full_path":           model_path,
            "metadata_available":  meta is not None,
            "model_name":          meta.model_name   if meta else fname.replace(".joblib", ""),
            "model_class":         meta.model_class  if meta else "unknown",
            "task":                meta.task         if meta else "unknown",
            "dataset":             meta.dataset      if meta else "unknown",
            "saved_at":            meta.saved_at     if meta else "",
            "n_features":          meta.n_features   if meta else None,
            "test_metrics":        meta.test_metrics if meta else {},
        }
        result.append(entry)
    return result


def list_all_models() -> dict[str, list[dict]]:
    """Return models from both steel and SKAB directories."""
    return {
        "steel": list_models(STEEL_MODELS_DIR),
        "skab":  list_models(SKAB_MODELS_DIR),
    }


# ---------------------------------------------------------------------------
# Convenience: load the Phase 1 XGBoost model
# ---------------------------------------------------------------------------

def load_xgboost_steel() -> tuple[Any, ModelMetadata | None]:
    """Load the Phase 1 XGBoost steel energy forecasting model."""
    return load_model("xgboost_steel_energy", STEEL_MODELS_DIR)
