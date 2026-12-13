"""Rebuild bounded histories for market factors without rewriting trusted rows."""
from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
import json
from hashlib import sha256
from pathlib import Path

import pandas as pd

from src.automation.scheduling.rollback_control import RollbackWindow
from src.proj import CALENDAR, DB
from src.res.factor.calculator import MarketFactorUpdater
from src.res.factor.calculator.factor_calc import MarketFactorCalculator

from .rollback_transaction import RollbackStage

__all__ = ['market_factor_stage']


@dataclass(frozen=True)
class _History:
    calculator: MarketFactorCalculator
    dates: tuple[int, ...]

    def calculate(self) -> pd.DataFrame:
        end = self.dates[-1]
        frame = self.calculator.calc_history(end)
        if 'date' not in frame:
            raise ValueError(f'Market factor {self.calculator.factor_name} has no dates')
        rows = frame.loc[frame['date'].isin(self.dates)].sort_values('date').reset_index(drop=True)
        if tuple(rows['date']) != self.dates:
            raise ValueError(f'Incomplete replacement history for {self.calculator.factor_name}')
        return self.calculator.validate_value(rows, end, strict=True)


def market_factor_stage(
    window: RollbackWindow, calculators: Sequence[MarketFactorCalculator] | None = None,
    *, rebuilt_sources: Collection[Path] = (),
) -> RollbackStage | None:
    """Replace exactly the affected sessions using each market factor's full warmup."""
    selected = MarketFactorUpdater.calculators() if calculators is None else calculators
    jobs = []
    for calc in sorted(selected, key=lambda item: (item.level, item.factor_name)):
        if not isinstance(calc, MarketFactorCalculator):
            raise TypeError(f'Expected a market factor calculator, received {type(calc).__name__}')
        dates = CALENDAR.range(max(window.source_start, calc.init_date), min(window.cutoff, calc.final_date),
                               'td', until_today=False)
        if len(dates):
            jobs.append(_History(calc, tuple(map(int, dates))))
    if not jobs:
        return None

    def source_inventory() -> tuple[tuple[Path, ...], str]:
        sources = tuple(sorted({path for job in jobs for path in job.calculator.history_sources()}))
        values = [job.calculator.history_config() for job in jobs]
        digest = sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()
        return sources, digest

    sources, fingerprint = source_inventory()
    rebuilt = frozenset(rebuilt_sources)
    inputs = tuple(path for path in sources if path not in rebuilt)
    requires = tuple(path for path in sources if path in rebuilt)

    def check_sources() -> None:
        if source_inventory() != (sources, fingerprint):
            raise ValueError('Market factor input inventory changed after rollback planning')

    def write() -> None:
        check_sources()
        for job in jobs:
            replacement = job.calculate()
            calc = job.calculator
            old = calc.load_factor()
            output = replacement
            if not old.empty:
                preserved = old.loc[~old['date'].isin(job.dates)]
                output = pd.concat([preserved, replacement], ignore_index=True).sort_values('date')
            if not DB.save(output, calc.db_src, calc.db_key, vb_level='never'):
                raise OSError(f'Could not publish market factor {calc.factor_name}')
            saved = calc.load_factor()
            pd.testing.assert_frame_equal(saved, output.reset_index(drop=True), check_dtype=False)

    def verify() -> None:
        check_sources()
        for job in jobs:
            frame = job.calculator.load_factor()
            saved = frame.loc[frame['date'].isin(job.dates)].sort_values('date').reset_index(drop=True)
            pd.testing.assert_frame_equal(saved, job.calculate(), check_dtype=False)

    outputs = tuple(job.calculator.target_path() for job in jobs)
    return RollbackStage('market-factors', outputs, write, verify, inputs=inputs,
                         input_fingerprint=fingerprint, requires=requires)
