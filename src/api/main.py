"""
main.py  –  NEXORA SYNAPSE FastAPI application entry point.

Start the server:
    cd <project_root>
    python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

Swagger UI:
    http://localhost:8000/docs

ReDoc:
    http://localhost:8000/redoc

IMPORTANT SAFETY NOTICE
------------------------
This API is advisory only.  It MUST NOT be used to directly control,
start, stop, or modify machine operation.  All outputs are recommendations
for qualified human review.
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

# Ensure src/ is on path regardless of how the module is loaded
_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from utils import get_logger
from api.dependencies import load_all_at_startup
from api.routers import health, sensors, machine, forecasting, anomaly, energy, models_info

logger = get_logger("nexora_api")

# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models once at startup; nothing to clean up at shutdown."""
    logger.info("NEXORA SYNAPSE API starting – loading models...")
    load_all_at_startup()
    logger.info("API ready.")
    yield
    logger.info("API shutting down.")


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="NEXORA SYNAPSE – Industrial AI API",
    description=(
        "AI-enabled industrial energy management and anomaly monitoring. "
        "**All outputs are advisory and must be reviewed by qualified personnel. "
        "This system does not control machinery.**"
    ),
    version="2.0.0",
    contact={"name": "Mohamed Adel Mohamed"},
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ---------------------------------------------------------------------------
# Global exception handler
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled exception on %s: %s", request.url, exc)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)},
    )

# ---------------------------------------------------------------------------
# Include routers
# ---------------------------------------------------------------------------

app.include_router(health.router)
app.include_router(sensors.router)
app.include_router(machine.router)
app.include_router(forecasting.router)
app.include_router(anomaly.router)
app.include_router(energy.router)
app.include_router(models_info.router)
