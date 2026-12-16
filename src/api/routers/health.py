"""health.py – /health endpoint."""
import os, sys
_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from datetime import datetime, timezone
from fastapi import APIRouter
from api.schemas import HealthResponse

router = APIRouter(tags=["System"])
VERSION = "2.0.0"

@router.get("/health", response_model=HealthResponse, summary="API health check")
def health_check():
    """Returns API status and timestamp. Use to verify the service is running."""
    return HealthResponse(
        status="ok",
        version=VERSION,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
