"""
energy.py  –  /api/v1/bill-estimation, /api/v1/co2-estimation endpoints.
"""
from __future__ import annotations
import os, sys
_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from fastapi import APIRouter, HTTPException
from api.schemas import (
    BillEstimationRequest, BillEstimationResponse,
    CO2EstimationRequest, CO2EstimationResponse,
)
from bill_estimation import TariffTier, TariffConfig, estimate_bill
from co2_estimation import EmissionFactorConfig, estimate_co2

router = APIRouter(prefix="/api/v1", tags=["Energy"])


@router.post("/bill-estimation", response_model=BillEstimationResponse,
             summary="Estimate electricity bill (advisory estimate only)")
def estimate_electricity_bill(req: BillEstimationRequest):
    """
    Estimate electricity cost from energy consumption using a caller-supplied tariff.

    **This is an estimate only — not an official bill.**
    The caller is responsible for providing accurate, verified tariff data.
    No tariff values are hardcoded in this service.
    """
    # Resolve energy input
    if req.total_kwh is not None:
        total_kwh = req.total_kwh
    else:
        total_kwh = sum(req.kwh_readings)

    # Build TariffConfig from request
    try:
        tiers = [
            TariffTier(
                name=t.name,
                rate_per_kwh=t.rate_per_kwh,
                threshold_kwh=t.threshold_kwh,
            )
            for t in req.tiers
        ]
        cfg = TariffConfig(
            currency=req.currency,
            tiers=tiers,
            fixed_charge=req.fixed_charge,
            additional_charges=req.additional_charges,
            tariff_name=req.tariff_name,
            tariff_source=req.tariff_source,
        )
    except (ValueError, TypeError) as e:
        raise HTTPException(status_code=422, detail=str(e))

    try:
        result = estimate_bill(total_kwh=total_kwh, config=cfg)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return BillEstimationResponse(
        is_estimate=result.is_estimate,
        tariff_name=result.tariff_name,
        currency=result.currency,
        total_kwh=result.total_kwh,
        energy_cost=result.energy_cost,
        fixed_charge=result.fixed_charge,
        additional_charges=result.additional_charges,
        total_bill=result.total_bill,
        tier_breakdown=result.tier_breakdown,
        warnings=result.warnings,
        calculation_note=result.calculation_note,
    )


@router.post("/co2-estimation", response_model=CO2EstimationResponse,
             summary="Estimate CO2 emissions from energy consumption")
def estimate_co2_emissions(req: CO2EstimationRequest):
    """
    Estimate CO2 equivalent emissions from energy consumption using a
    caller-supplied emission factor.

    **This is an estimate only.**
    The caller must supply a verified, region-specific emission factor.
    Do not apply a foreign factor to Egyptian operations without verification.
    """
    if req.total_kwh is not None:
        total_kwh = req.total_kwh
    else:
        total_kwh = sum(req.kwh_readings)

    try:
        cfg = EmissionFactorConfig(
            factor_kg_per_kwh=req.factor_kg_per_kwh,
            factor_source=req.factor_source,
            region=req.region,
            reference_year=req.reference_year,
        )
    except (ValueError, TypeError) as e:
        raise HTTPException(status_code=422, detail=str(e))

    try:
        result = estimate_co2(total_kwh=total_kwh, config=cfg)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return CO2EstimationResponse(
        is_estimate=result.is_estimate,
        total_kwh=result.total_kwh,
        factor_kg_per_kwh=result.factor_kg_per_kwh,
        factor_source=result.factor_source,
        region=result.region,
        reference_year=result.reference_year,
        total_co2_kg=result.total_co2_kg,
        total_co2_tonnes=result.total_co2_tonnes,
        warnings=result.warnings,
        calculation_note=result.calculation_note,
    )
