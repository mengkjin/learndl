"""Rebuild pooling weights and their factor cross-sections as one stage."""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.automation.scheduling.rollback_control import RollbackWindow
from src.data import DATAVENDOR
from src.proj import CALENDAR, DB
from src.res.factor.calculator import PoolingFactorUpdater
from src.res.factor.calculator.factor_calc import (
    AffiliateFactorCalculator, FactorCalculator, PoolingCalculator, StockFactorCalculator,
    WeightedPoolingCalculator, existing_factor_inputs,
)
from src.res.factor.defs.pooling.level0.weighted.event_momentum import EventSignal, event_factor_momentum

from .rollback_transaction import RollbackStage

__all__ = ['pooling_factor_stage']


@dataclass(frozen=True)
class _Pooling:
    calculator: PoolingCalculator
    dates: tuple[int, ...]

    def outputs(self) -> tuple[Path, ...]:
        calc = self.calculator
        factors = tuple(calc.target_path(date) for date in self.dates)
        if isinstance(calc, WeightedPoolingCalculator):
            return (DB.path('pooling_weight', calc.db_key), *factors)
        return factors

    def rebuild(self) -> None:
        calc = self.calculator
        if isinstance(calc, WeightedPoolingCalculator):
            actual = tuple(map(int, calc.update_calendar.slice(self.dates[0], self.dates[-1])))
            if actual != self.dates:
                raise ValueError(f'Pooling weight calendar changed for {calc.factor_name}')
            calc.update_all_pooling_weight(date=self.dates[-1], overwrite=True, start=self.dates[0])
        for date in self.dates:
            if not calc.update_day_factor(date, overwrite=True):
                raise OSError(f'Could not publish {calc.factor_name} at {date}')

    def verify(self) -> None:
        calc = self.calculator
        if isinstance(calc, WeightedPoolingCalculator):
            weights = calc.load_pooling_weight()
            scoped = weights.loc[weights['date'].isin(self.dates)].sort_values('date')
            names = list(calc.sub_factors)
            if (tuple(scoped['date']) != self.dates or not set(names).issubset(scoped.columns)
                    or not np.isfinite(scoped.loc[:, names].to_numpy(dtype=float)).all()):
                raise ValueError(f'Incomplete rollback weight series for {calc.factor_name}')
        for date in self.dates:
            panel = calc.load_factor(date)
            if panel.empty or 'secid' not in panel or not panel['secid'].is_unique:
                raise ValueError(f'Incomplete rollback pooling factor {calc.factor_name} at {date}')
            calc.validate_value(panel, date, strict=True)


def _event_inputs(calc: PoolingCalculator, dates: tuple[int, ...]) -> set[Path]:
    paths = {DB.path('trade', 'adjprice', date) for date in dates}
    for name in calc.sub_factors:
        subfactor = FactorCalculator.get(name.lstrip('+-'))
        if isinstance(subfactor, StockFactorCalculator):
            paths.update(subfactor.target_path(date) for date in dates)
        elif isinstance(subfactor, AffiliateFactorCalculator) and subfactor.load_db_src == 'models':
            paths.update(DB.path(subfactor.load_db_src, subfactor.load_db_key, date) for date in dates)
        else:
            raise ValueError(f'No bounded pooling input policy for {subfactor.factor_name}')
    return paths


def pooling_factor_stage(
    window: RollbackWindow, *, verified_inputs: Collection[Path], immutable_inputs: Collection[Path],
) -> RollbackStage | None:
    """Freeze the exact factor and weight files after their upstream inputs are planned."""
    jobs = []
    for calc in sorted(PoolingFactorUpdater.calculators(), key=lambda item: (item.level, item.factor_name)):
        if not isinstance(calc, PoolingCalculator):
            raise TypeError(f'Expected pooling calculator, received {type(calc).__name__}')
        dates = tuple(sorted(map(int, calc.target_dates(window.source_start, window.cutoff, overwrite=True))))
        if dates:
            if dates[0] < window.source_start or dates[-1] > window.cutoff:
                raise ValueError(f'Pooling jobs for {calc.factor_name} exceed the rollback window')
            jobs.append(_Pooling(calc, dates))
    if not jobs:
        return None
    required = {DB.path('market_factor', name) for name in EventSignal.events}
    historical = set(immutable_inputs)
    affected = tuple(map(int, CALENDAR.range(window.source_start, window.cutoff, 'td', until_today=False)))
    warmup = tuple(map(int, CALENDAR.trailing(window.trusted, 36)))
    for job in jobs:
        if not isinstance(job.calculator, event_factor_momentum):
            raise ValueError(f'No bounded pooling input policy for {job.calculator.factor_name}')
        required.update(_event_inputs(job.calculator, affected))
        historical.update(_event_inputs(job.calculator, warmup))
    if missing := required.difference(verified_inputs):
        raise ValueError(f'Pooling inputs need verified upstream outputs: {sorted(missing)}')

    def write() -> None:
        DATAVENDOR.clear_all()
        with existing_factor_inputs():
            for job in jobs:
                job.rebuild()

    def verify() -> None:
        for job in jobs:
            job.verify()

    outputs = tuple(path for job in jobs for path in job.outputs())
    return RollbackStage('pooling-factors', outputs, write, verify,
                         inputs=tuple(sorted(historical)), requires=tuple(sorted(verified_inputs)))
