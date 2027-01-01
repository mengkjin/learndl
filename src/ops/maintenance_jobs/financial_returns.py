"""Rebuild versioned statistics and CNE5-dependent event factors inside a reviewed generation."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.ops.nightly_factor_repair import Repair, _stats
from src.proj import DB, PATH, Dates, Load
from src.res.factor.calculator import FactorCalculator
from src.res.factor.calculator.factor_calc import WeightedPoolingCalculator, existing_factor_inputs
from src.res.factor.calculator.publication import merge_stats
from src.res.factor.calculator.validation import validate_factor_dates, validate_pooling_weights
from src.res.factor.defs.stock.level0.behavior import correlation_beta
from src.res.factor.defs.stock.level1.behavior import momentum_umr_raw

from .financial_pit import _publish

__all__ = ['MARKET_FACTORS', 'EVENT_FACTORS', 'statistics_dates', 'statistics_inventory',
           'rebuild_statistics', 'rebuild_weights']

MARKET_FACTORS = (*correlation_beta.__all__, *momentum_umr_raw.__all__,
                  'mom_ltampl_v2', 'corr_slicevol1m', 'beta_slicevol1m')
EVENT_FACTORS = ('event_factor_momentum', 'event_factor_momentum_test')
_PERIODS = ('daily', 'weekly')


def _dates(path: Path) -> list[int]:
    """Old values are incompatible. Only the business keys define rebuild obligations."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Invalid statistics source {path}')
    dates = Load.pandas(path, missing_ok=False, key_column=None)['date']
    if dates.empty or dates.isna().any() or not dates.is_unique or not dates.eq(dates.astype(int)).all():
        raise ValueError(f'Invalid statistics dates in {path}')
    return sorted(map(int, dates))


def statistics_dates(name: str) -> dict[str, list[int]]:
    result = {}
    for period in _PERIODS:
        path = DB.DBPath.PathExact(f'factor_stats_{period}', name)
        if path.exists():
            result[period] = _dates(path)
    return result


def statistics_inventory(baseline: Path | None = None) -> dict[str, dict[str, list[int]]]:
    """Industry IC and compounded returns change even for factors with unchanged values."""
    result: dict[str, dict[str, list[int]]] = {}
    for period in _PERIODS:
        folder = DB.DBPath.Parent(f'factor_stats_{period}')
        if baseline is not None:
            folder = baseline / 'data' / folder.relative_to(PATH.data)
        for path in sorted(folder.glob('*.feather')):
            if not path.name.startswith('.'):
                result.setdefault(path.stem, {})[period] = _dates(path)
    return result


def rebuild_statistics(book: Repair, targets: dict[str, dict[str, list[int]]]) -> None:
    """Start each table from its first new batch, then resume ordinary version-checked appends."""
    with existing_factor_inputs():
        for name, periods in targets.items():
            calc = FactorCalculator.get(name)
            prior = book.read('stats-plan', name)
            if prior is None:
                book.mark('stats-plan', name, periods)
            elif prior != periods:
                raise ValueError(f'Changed statistics plan for {name}')
            for period, days in periods.items():
                if not days:
                    continue
                first = days[:40]
                item = f'{name}/{period}/{first[0]}-{first[-1]}'
                if book.read('stats', item):
                    continue
                book.guard(item=item)
                series = getattr(calc.Factor(Dates(first)), f'{period}_stats')()
                validate_factor_dates(series, first, item)
                fresh = merge_stats(pd.DataFrame(), series, item)
                _publish(book, fresh, f'factor_stats_{period}', calc.db_key, None)
                book.mark('stats', item)
            _stats(book, [calc], {name: []})


def rebuild_weights(book: Repair, calc: FactorCalculator, days: list[int]) -> None:
    """Recalculate exactly the frozen weight and cross-section scope, including retired history."""
    if not isinstance(calc, WeightedPoolingCalculator):
        raise TypeError(f'Expected a weighted pooling factor: {calc.factor_name}')
    name = calc.factor_name
    if not days:
        return
    receipt = book.read('pooling_weights', name)
    if receipt is not None:
        if receipt != days:
            raise ValueError(f'Changed pooling scope for {name}')
        return
    book.guard(item=f'weights/{name}')
    previous = calc.load_pooling_weight()
    validate_factor_dates(previous, days, name)
    with existing_factor_inputs():
        weights = calc.calc_pooling_weight(dates=days, overwrite=True)
    validate_pooling_weights(weights, days, calc.sub_factors, name)
    _publish(book, weights, 'pooling_weight', calc.db_key, None)
    vars(calc).pop('loaded_weight', None)
    book.mark('pooling_weights', name, days)
