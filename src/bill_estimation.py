"""
bill_estimation.py  –  Tiered electricity bill estimation from energy consumption data.

IMPORTANT DISCLAIMER:
    All results produced by this module are ESTIMATES only.
    They are not official electricity bills.
    No tariff values are hardcoded here — all rates and charges must be
    supplied by the caller via a TariffConfig instance.
    The caller is responsible for using accurate, verified tariff data.

Typical usage
-------------
    from bill_estimation import TariffTier, TariffConfig, estimate_bill

    tiers = [
        TariffTier(name="Tier 1", rate_per_kwh=0.30, threshold_kwh=50.0),
        TariffTier(name="Tier 2", rate_per_kwh=0.75, threshold_kwh=200.0),
        TariffTier(name="Tier 3", rate_per_kwh=1.20, threshold_kwh=None),
    ]
    cfg = TariffConfig(
        currency="EGP",          # caller's responsibility to verify
        tiers=tiers,
        fixed_charge=5.0,
        tariff_name="Example",
        tariff_source="Caller-verified tariff table 2024",
        valid_from="2024-01-01",
    )
    result = estimate_bill(total_kwh=320.0, config=cfg)
    print(result.total_bill, result.currency)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class TariffTier:
    """
    One tier in a tiered electricity tariff.

    Parameters
    ----------
    name           : Human-readable tier label (e.g. "Tier 1").
    rate_per_kwh   : Cost per kWh in the caller-specified currency unit.
                     The currency unit is defined in :class:`TariffConfig`.
    threshold_kwh  : Upper boundary (kWh) for this tier.
                     ``None`` means this tier has no upper limit (last tier).
    """

    name: str
    rate_per_kwh: float
    threshold_kwh: Optional[float]   # None = unlimited (applies to the last tier)


@dataclass
class TariffConfig:
    """
    Full tariff definition.  All monetary values use ``currency``.

    Parameters
    ----------
    currency           : Currency code or label (e.g. "EGP", "USD").
                         The caller must supply a correct, verified tariff.
    tiers              : At least one :class:`TariffTier` in ascending order.
    fixed_charge       : Monthly/billing-period fixed charge (same currency).
    additional_charges : Named additional charges (taxes, distribution fees, …).
    tariff_name        : Label for the tariff (for logging and output traceability).
    tariff_source      : Source citation (e.g. "Ministry Decree 123/2024").
    valid_from         : ISO date string when this tariff became effective.
    """

    currency: str = "UNITS"
    tiers: list = field(default_factory=list)
    fixed_charge: float = 0.0
    additional_charges: dict = field(default_factory=dict)
    tariff_name: str = "unnamed"
    tariff_source: str = ""
    valid_from: str = ""

    def __post_init__(self) -> None:
        if not self.tiers:
            raise ValueError(
                "TariffConfig.tiers must contain at least one TariffTier."
            )

        for i, tier in enumerate(self.tiers):
            if tier.rate_per_kwh < 0:
                raise ValueError(
                    f"TariffTier '{tier.name}' has a negative rate "
                    f"({tier.rate_per_kwh}). All rates must be >= 0."
                )

        # Validate that thresholds are monotonically increasing
        prev_threshold = 0.0
        for i, tier in enumerate(self.tiers[:-1]):  # last tier may be None
            if tier.threshold_kwh is None:
                raise ValueError(
                    f"TariffTier '{tier.name}' at index {i} has threshold_kwh=None, "
                    "but only the last tier may be unlimited."
                )
            if tier.threshold_kwh <= prev_threshold:
                raise ValueError(
                    f"TariffTier thresholds must be strictly increasing. "
                    f"Tier '{tier.name}' threshold {tier.threshold_kwh} <= "
                    f"previous threshold {prev_threshold}."
                )
            prev_threshold = tier.threshold_kwh

        # Last tier must be None (unlimited) or have a threshold > previous
        last = self.tiers[-1]
        if last.threshold_kwh is not None and last.threshold_kwh <= prev_threshold:
            raise ValueError(
                f"Last TariffTier '{last.name}' threshold {last.threshold_kwh} "
                f"must exceed the previous tier's threshold ({prev_threshold}), "
                "or be None to indicate an unlimited tier."
            )


# ---------------------------------------------------------------------------

@dataclass
class BillEstimateResult:
    """
    Result of an electricity bill estimation.

    ``is_estimate`` is always ``True``; this module never produces an official bill.
    """

    is_estimate: bool = True          # always True
    tariff_name: str = ""
    currency: str = "UNITS"
    total_kwh: float = 0.0

    # Breakdown per tier: {"tier_name", "kwh_in_tier", "rate", "cost"}
    tier_breakdown: list = field(default_factory=list)

    energy_cost: float = 0.0
    fixed_charge: float = 0.0
    additional_charges: dict = field(default_factory=dict)
    total_bill: float = 0.0
    warnings: list = field(default_factory=list)
    calculation_note: str = (
        "This is an estimate only. It is not an official electricity bill."
    )


# ---------------------------------------------------------------------------
# Core calculation
# ---------------------------------------------------------------------------

def estimate_bill(total_kwh: float, config: TariffConfig) -> BillEstimateResult:
    """
    Estimate the electricity bill for *total_kwh* consumption using *config*.

    Parameters
    ----------
    total_kwh : Total energy consumption for the billing period (kWh).
    config    : :class:`TariffConfig` with verified tariff data.

    Returns
    -------
    :class:`BillEstimateResult`

    Raises
    ------
    ValueError
        If *config* is ``None``.
    """
    if config is None:
        raise ValueError(
            "TariffConfig is required. No tariff has been configured. "
            "Create a TariffConfig with the appropriate rates for your region."
        )

    warnings: list[str] = []
    tier_breakdown: list[dict] = []

    if total_kwh <= 0:
        warnings.append(
            f"total_kwh={total_kwh:.4f} is <= 0; returning zero energy cost."
        )
        return BillEstimateResult(
            tariff_name=config.tariff_name,
            currency=config.currency,
            total_kwh=total_kwh,
            tier_breakdown=[],
            energy_cost=0.0,
            fixed_charge=config.fixed_charge,
            additional_charges=dict(config.additional_charges),
            total_bill=config.fixed_charge + sum(config.additional_charges.values()),
            warnings=warnings,
        )

    # Apply tiered tariff
    remaining_kwh = float(total_kwh)
    energy_cost = 0.0
    prev_threshold = 0.0

    for i, tier in enumerate(config.tiers):
        if remaining_kwh <= 0:
            break

        is_last = (i == len(config.tiers) - 1)

        if is_last or tier.threshold_kwh is None:
            # Last tier absorbs all remaining consumption
            kwh_in_tier = remaining_kwh
        else:
            tier_capacity = tier.threshold_kwh - prev_threshold
            kwh_in_tier = min(remaining_kwh, tier_capacity)

        cost = kwh_in_tier * tier.rate_per_kwh
        energy_cost += cost
        tier_breakdown.append({
            "tier_name":   tier.name,
            "kwh_in_tier": round(kwh_in_tier, 4),
            "rate":        tier.rate_per_kwh,
            "cost":        round(cost, 4),
        })

        remaining_kwh -= kwh_in_tier
        if tier.threshold_kwh is not None:
            prev_threshold = tier.threshold_kwh

    if remaining_kwh > 1e-6:
        warnings.append(
            f"{remaining_kwh:.4f} kWh could not be assigned to any tier. "
            "Check that the last tier has threshold_kwh=None."
        )

    additional_total = sum(config.additional_charges.values())
    total_bill = energy_cost + config.fixed_charge + additional_total

    logger.info(
        "Bill estimate [%s]: %.2f kWh → %s %.2f (energy=%.2f, fixed=%.2f, additional=%.2f)",
        config.tariff_name, total_kwh, config.currency,
        total_bill, energy_cost, config.fixed_charge, additional_total,
    )

    return BillEstimateResult(
        tariff_name=config.tariff_name,
        currency=config.currency,
        total_kwh=total_kwh,
        tier_breakdown=tier_breakdown,
        energy_cost=round(energy_cost, 4),
        fixed_charge=config.fixed_charge,
        additional_charges=dict(config.additional_charges),
        total_bill=round(total_bill, 4),
        warnings=warnings,
    )


def estimate_bill_from_series(
    kwh_series,
    config: TariffConfig,
    interval_hours: float = 0.25,
) -> BillEstimateResult:
    """
    Estimate bill from a series of per-interval kWh readings.

    Parameters
    ----------
    kwh_series      : ``pd.Series`` or list of kWh readings (one per interval).
    config          : :class:`TariffConfig` with verified tariff data.
    interval_hours  : Duration of each reading interval in hours.
                      Default ``0.25`` = 15-minute intervals (the steel dataset rate).
                      This parameter is for documentation purposes; the values in
                      *kwh_series* are assumed to already be in kWh per interval.

    Returns
    -------
    :class:`BillEstimateResult`
    """
    if isinstance(kwh_series, pd.Series):
        total_kwh = float(kwh_series.sum())
        n_readings = len(kwh_series)
    else:
        series_list = list(kwh_series)
        total_kwh = sum(float(v) for v in series_list)
        n_readings = len(series_list)

    logger.info(
        "estimate_bill_from_series: %d readings, total %.4f kWh (interval=%.4f h)",
        n_readings, total_kwh, interval_hours,
    )
    result = estimate_bill(total_kwh, config)
    result.warnings.insert(
        0,
        f"Derived from {n_readings} interval readings "
        f"({interval_hours * 60:.0f}-minute intervals, assumed). "
        f"Total: {total_kwh:.4f} kWh.",
    )
    return result
