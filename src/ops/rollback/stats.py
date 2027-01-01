"""Recalculate only mature factor statistics affected by a rollback."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from src.ops.scheduling.rollback_control import RollbackWindow
from src.data import DATAVENDOR
from src.proj import Base, CALENDAR, DB, Dates
from src.res.factor.calculator import FactorStatsUpdater
from src.res.factor.calculator.factor_calc import FactorCalculator, existing_factor_inputs
from src.shared.numeric.return_version import check_stats_history, require_current_returns
from src.shared.numeric.factor_groups import GROUPING_VERSION
from src.res.factor.calculator.validation import validate_factor_dates

from .transaction import RollbackStage

__all__ = ['factor_stats_stage']

_HORIZONS: dict[Base.lit.FactorStatsPeriod, int] = {'daily': 1, 'weekly': 5}


@dataclass(frozen=True)
class _StatsJob:
    calc: FactorCalculator
    period: Base.lit.FactorStatsPeriod
    dates: Dates

    @property
    def table(self) -> str:
        return f'factor_stats_{self.period}'


def _save(frame: pd.DataFrame, source: str, key: str) -> None:
    if not DB.save(frame, source, key, vb_level='never'):
        raise OSError(f'Could not publish rollback statistics for {source}/{key}')


def factor_stats_stage(window: RollbackWindow, planned_dates: Mapping[str, Dates]) -> RollbackStage | None:
    """Plan matured stats from existing or already planned upstream factor dates."""
    jobs: list[_StatsJob] = []
    calculators = FactorStatsUpdater.calculators()
    for period, horizon in _HORIZONS.items():
        first = int(CALENDAR.td(window.source_start, -horizon))
        mature = int(CALENDAR.td(window.cutoff, -horizon))
        if first < window.derived_start:
            raise ValueError(f'The rollback window does not cover the earliest affected {period} statistics')
        for calc in sorted(calculators, key=lambda item: item.factor_name):
            existing = calc.stored_dates(first, mature)
            planned = planned_dates.get(calc.factor_name, Dates()).slice(first, mature)
            targets = existing.union(planned)
            if targets:
                jobs.append(_StatsJob(calc, period, targets))
    if not jobs:
        return None

    def write() -> None:
        DATAVENDOR.clear_all()
        with existing_factor_inputs():
            for job in jobs:
                job.calc.update_periodic_stats(job.period, job.dates, overwrite=True, save=_save,
                                               log_success=False, require_complete=True)

    def verify() -> None:
        for job in jobs:
            frame = DB.load(job.table, job.calc.db_key, vb_level='never', missing_ok=False)
            check_stats_history(frame, job.table)
            validate_factor_dates(frame, job.dates, f'{job.calc.factor_name}/{job.period}', exact=False)
            rows = frame.loc[frame['date'].isin(job.dates.dates)]
            require_current_returns(rows, job.table)
            if not rows['grouping_version'].eq(GROUPING_VERSION).all():
                raise ValueError(f'Incomplete rollback statistics for {job.calc.factor_name}/{job.period}')

    paths = tuple(DB.path(job.table, job.calc.db_key) for job in jobs)
    return RollbackStage('factor-statistics', paths, write, verify)
