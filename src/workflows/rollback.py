"""Orchestrate rollback across data, factor, and preprocessing domains."""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import TYPE_CHECKING

from src.data import PreProcessorTask
from src.proj import Base, CALENDAR, MACHINE, Logger
from src.res.factor.api import FactorUpdaterAPI
from src.res.factor.fmp.annual_inputs import refresh_daily
from src.workflows.update_records import print_update_records, wrap_update

if TYPE_CHECKING:
    from src.api.pkgs.factor import FactorAPI

__all__ = ["rollback_update"]


def _rollback_cutoff(last_trusted: int) -> int:
    try:
        if not 19000101 <= last_trusted <= 99991231:
            raise ValueError
        datetime.strptime(str(last_trusted), "%Y%m%d")
    except (TypeError, ValueError):
        raise ValueError("The last trusted trading day must be a valid YYYYMMDD date.") from None
    if int(CALENDAR.td(last_trusted)) != last_trusted:
        raise ValueError(f"{last_trusted} is not a trading day.")
    cutoff = int(CALENDAR.td(CALENDAR.update_to()))
    if last_trusted > cutoff:
        raise ValueError("The last trusted trading day is after the available update cutoff.")
    updated = CALENDAR.updated()
    if last_trusted > updated:
        raise ValueError(f"The trusted day {last_trusted} is missing from the current trading data.")
    earliest = int(CALENDAR.td(updated, -10))
    if last_trusted < earliest:
        raise ValueError(f"The trusted day {last_trusted} precedes the ten-session limit ({earliest}).")
    return cutoff


def _verify_factor_rollback_support() -> None:
    required = (
        ("market", FactorUpdaterAPI.Market), ("stock", FactorUpdaterAPI.Stock),
        ("pooling", FactorUpdaterAPI.Pooling), ("statistics", FactorUpdaterAPI.Stats),
    )
    missing = [name for name, updater in required if Base.UpdateType.ROLLBACK not in updater.ACCEPTABLE_UPDATE_TYPES]
    if missing:
        message = ", ".join(missing)
        raise RuntimeError(f"Factor rollback is unavailable for {message}. No data was changed.")


def rollback_update(rollback_date: int, *, data_rollback: Callable[[int], None], factors: type[FactorAPI]) -> None:
    """Apply the existing rollback sequence using the endpoint's domain services."""
    if not MACHINE.updatable:
        Logger.conclude(f'{MACHINE.name} is not updatable, skip rollback update' , level = 'error')
        return
    cutoff = _rollback_cutoff(rollback_date)
    if rollback_date == cutoff:
        Logger.conclude(f"No trading sessions to rebuild after {rollback_date}.")
        return
    _verify_factor_rollback_support()
    data_rollback(rollback_date)
    refresh_daily()
    factors.rollback_market_factors(rollback_date)
    factors.rollback_stock_factors(rollback_date , timeout = 10)
    factors.rollback_affiliate_factors(rollback_date)
    factors.rollback_pooling_factors(rollback_date , timeout = 10)
    factors.rollback_factor_stats(rollback_date)
    factors.export_factor_table()
    wrap_update(PreProcessorTask.rollback , 'rollback preprocessed data for predict' , rollback_date = rollback_date , frame = 'predict' , confirm = False)
    wrap_update(PreProcessorTask.rollback , 'rollback preprocessed data for fit' , rollback_date = rollback_date , frame = 'fit' , confirm = False)

    print_update_records()
