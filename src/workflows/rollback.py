"""Orchestrate rollback across data, factor, and preprocessing domains."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from src.data import PreProcessorTask
from src.proj import CALENDAR, MACHINE, Logger
from src.res.factor.fmp.annual_inputs import refresh_daily
from src.workflows.update_records import print_update_records, wrap_update

if TYPE_CHECKING:
    from src.api.pkgs.factor import FactorAPI

__all__ = ["rollback_update"]


def rollback_update(rollback_date: int, *, data_rollback: Callable[[int], None], factors: type[FactorAPI]) -> None:
    """Apply the existing rollback sequence using the endpoint's domain services."""
    if not MACHINE.updatable:
        Logger.conclude(f'{MACHINE.name} is not updatable, skip rollback update' , level = 'error')
        return
    CALENDAR.check_rollback_date(rollback_date)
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
