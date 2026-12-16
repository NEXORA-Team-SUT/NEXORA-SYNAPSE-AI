"""
dependencies.py  –  Shared FastAPI dependencies (model loading, caching).

Models are loaded ONCE at startup and reused across requests.
Training never happens inside a request handler.
"""

from __future__ import annotations

import os
import sys
import logging
from functools import lru_cache
from typing import Any

# Ensure src/ is on path when imported from within the api package
_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from utils import get_logger
from model_manager import load_xgboost_steel, list_all_models, ModelMetadata

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# In-memory model cache (populated at startup)
# ---------------------------------------------------------------------------

_cache: dict[str, Any] = {}


def load_all_at_startup() -> None:
    """Call this once from the app lifespan — loads the Phase 1 XGBoost model."""
    global _cache
    try:
        model, meta = load_xgboost_steel()
        _cache["xgb_steel_model"]    = model
        _cache["xgb_steel_metadata"] = meta
        n_feat = meta.n_features if meta else "unknown"
        logger.info("XGBoost steel model loaded (%s features).", n_feat)
    except FileNotFoundError as e:
        logger.warning("XGBoost steel model not found at startup: %s", e)
        _cache["xgb_steel_model"]    = None
        _cache["xgb_steel_metadata"] = None
    except Exception as e:
        logger.error("Failed to load XGBoost steel model: %s", e)
        _cache["xgb_steel_model"]    = None
        _cache["xgb_steel_metadata"] = None


def get_xgb_steel():
    """FastAPI dependency: return (model, metadata). model may be None if not loaded."""
    return _cache.get("xgb_steel_model"), _cache.get("xgb_steel_metadata")


def get_all_model_info() -> dict[str, list]:
    """Return model registry info for the /api/v1/models endpoint."""
    return list_all_models()
