"""
co2_estimation.py  –  CO2 emissions estimation from electricity consumption.

IMPORTANT DISCLAIMER:
    All results produced by this module are ESTIMATES only.
    No emission factor is hardcoded here — all values must be supplied by the
    caller via an EmissionFactorConfig instance.
    The caller is responsible for using an accurate, verified emission factor
    for their grid region and reference year.
    Emission factors vary significantly by country, grid mix, and year.

Typical usage
-------------
    from co2_estimation import EmissionFactorConfig, estimate_co2

    cfg = EmissionFactorConfig(
        factor_kg_per_kwh=0.483,       # caller must supply verified value
        factor_source="IEA 2022 Egypt grid factor",
        region="Egypt",
        reference_year=2022,
    )
    result = estimate_co2(total_kwh=1500.0, config=cfg)
    print(result.total_co2_kg, result.total_co2_tonnes)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from utils import get_logger

logger = get_logger(__name__)

# Region names considered "home" regions for this project.
# A warning is issued when the caller uses a factor for a different region.
_HOME_REGIONS: set[str] = {"Egypt"}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class EmissionFactorConfig:
    """
    Emission factor configuration for a specific grid/region/year.

    Parameters
    ----------
    factor_kg_per_kwh : CO2-equivalent emissions per kWh (kg CO2-eq / kWh).
                        The caller must supply a verified value from a
                        credible source for the relevant grid and year.
    factor_source     : Citation for the factor (e.g. "IEA 2023").
    region            : Grid region the factor applies to (e.g. "Egypt").
    reference_year    : Year the factor was published/measured.
    unit_energy       : Energy unit (default "kWh").
    unit_emissions    : Emissions unit (default "kg_CO2").
    """

    factor_kg_per_kwh: float
    factor_source: str
    region: str
    reference_year: int
    unit_energy: str = "kWh"
    unit_emissions: str = "kg_CO2"

    def __post_init__(self) -> None:
        if self.factor_kg_per_kwh <= 0:
            raise ValueError(
                f"EmissionFactorConfig.factor_kg_per_kwh must be > 0, "
                f"got {self.factor_kg_per_kwh}. "
                "Supply the verified emission factor for your grid region."
            )
        if self.reference_year <= 1990:
            raise ValueError(
                f"EmissionFactorConfig.reference_year must be > 1990, "
                f"got {self.reference_year}. "
                "Use a modern, credible emission factor (post-1990)."
            )


# ---------------------------------------------------------------------------

@dataclass
class CO2EstimateResult:
    """
    Result of a CO2 emissions estimation.

    ``is_estimate`` is always ``True``; results are approximations only.
    """

    is_estimate: bool = True          # always True
    total_kwh: float = 0.0
    factor_kg_per_kwh: float = 0.0
    factor_source: str = ""
    region: str = ""
    reference_year: int = 0
    total_co2_kg: float = 0.0
    total_co2_tonnes: float = 0.0
    unit_energy: str = "kWh"
    unit_emissions: str = "kg_CO2"
    warnings: list = field(default_factory=list)
    calculation_note: str = (
        "This is an estimate. The emission factor may not reflect "
        "current grid conditions."
    )


# ---------------------------------------------------------------------------
# Core calculation
# ---------------------------------------------------------------------------

def estimate_co2(total_kwh: float, config: EmissionFactorConfig) -> CO2EstimateResult:
    """
    Estimate CO2 emissions for *total_kwh* of electricity consumption.

    Parameters
    ----------
    total_kwh : Total electricity consumption (kWh).
    config    : :class:`EmissionFactorConfig` with a verified emission factor.

    Returns
    -------
    :class:`CO2EstimateResult`

    Raises
    ------
    ValueError
        If *config* is ``None``.
    """
    if config is None:
        raise ValueError(
            "EmissionFactorConfig is required. No emission factor has been configured. "
            "Create an EmissionFactorConfig with the appropriate factor for your region."
        )

    warnings: list[str] = []

    # Warn if the factor's region is not a known home region
    if config.region not in _HOME_REGIONS:
        warnings.append(
            f"Emission factor region is '{config.region}', which is not in the "
            f"expected home region set {sorted(_HOME_REGIONS)}. "
            "Verify that this factor is appropriate for your electricity grid."
        )

    if total_kwh <= 0:
        warnings.append(
            f"total_kwh={total_kwh:.4f} is <= 0; returning zero emissions."
        )
        return CO2EstimateResult(
            total_kwh=total_kwh,
            factor_kg_per_kwh=config.factor_kg_per_kwh,
            factor_source=config.factor_source,
            region=config.region,
            reference_year=config.reference_year,
            total_co2_kg=0.0,
            total_co2_tonnes=0.0,
            unit_energy=config.unit_energy,
            unit_emissions=config.unit_emissions,
            warnings=warnings,
        )

    total_co2_kg = total_kwh * config.factor_kg_per_kwh
    total_co2_tonnes = total_co2_kg / 1000.0

    logger.info(
        "CO2 estimate [%s, %d]: %.4f kWh × %.4f kg/kWh = %.2f kg CO2 (%.4f t)",
        config.region, config.reference_year,
        total_kwh, config.factor_kg_per_kwh,
        total_co2_kg, total_co2_tonnes,
    )

    return CO2EstimateResult(
        total_kwh=total_kwh,
        factor_kg_per_kwh=config.factor_kg_per_kwh,
        factor_source=config.factor_source,
        region=config.region,
        reference_year=config.reference_year,
        total_co2_kg=round(total_co2_kg, 4),
        total_co2_tonnes=round(total_co2_tonnes, 6),
        unit_energy=config.unit_energy,
        unit_emissions=config.unit_emissions,
        warnings=warnings,
    )


def estimate_co2_from_series(
    kwh_series,
    config: EmissionFactorConfig,
) -> CO2EstimateResult:
    """
    Estimate CO2 emissions from a series of per-interval kWh readings.

    Parameters
    ----------
    kwh_series : ``pd.Series`` or list of kWh values.
    config     : :class:`EmissionFactorConfig` with a verified emission factor.

    Returns
    -------
    :class:`CO2EstimateResult`
    """
    if isinstance(kwh_series, pd.Series):
        total_kwh = float(kwh_series.sum())
        n_readings = len(kwh_series)
    else:
        series_list = list(kwh_series)
        total_kwh = sum(float(v) for v in series_list)
        n_readings = len(series_list)

    logger.info(
        "estimate_co2_from_series: %d readings, total %.4f kWh",
        n_readings, total_kwh,
    )
    result = estimate_co2(total_kwh, config)
    result.warnings.insert(
        0,
        f"Derived from {n_readings} interval readings. Total: {total_kwh:.4f} kWh.",
    )
    return result
