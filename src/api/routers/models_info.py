"""
models_info.py  –  /api/v1/models endpoint.
"""
from __future__ import annotations
import os, sys
_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from fastapi import APIRouter
from api.schemas import ModelsResponse, ModelInfo
from api.dependencies import get_all_model_info

router = APIRouter(prefix="/api/v1", tags=["Models"])


@router.get("/models", response_model=ModelsResponse,
            summary="List all available trained models")
def list_models():
    """
    Return metadata for all trained models found in the models/ directory.
    Does not expose internal file paths.
    """
    info = get_all_model_info()

    def _to_schema(entry: dict) -> ModelInfo:
        return ModelInfo(
            model_name=entry.get("model_name", "unknown"),
            model_class=entry.get("model_class", "unknown"),
            task=entry.get("task", "unknown"),
            dataset=entry.get("dataset", "unknown"),
            saved_at=entry.get("saved_at", ""),
            n_features=entry.get("n_features"),
            test_metrics=entry.get("test_metrics", {}),
            metadata_available=entry.get("metadata_available", False),
        )

    return ModelsResponse(
        steel_models=[_to_schema(e) for e in info.get("steel", [])],
        skab_models=[_to_schema(e) for e in info.get("skab", [])],
    )
