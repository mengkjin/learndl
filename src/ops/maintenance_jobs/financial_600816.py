"""Replay the stored factors affected by the reviewed 600816 annual filing."""
from __future__ import annotations

from contextlib import closing
from functools import partial
from itertools import batched, groupby
import sqlite3
from typing import Literal

import pandas as pd

from src.ops.maintenance_stages import namespace, progress, stage
from src.ops.nightly_factor_repair import Repair
from src.ops.nightly_maintenance import disk_reserve_gib
from src.ops.scheduling.data_maintenance import show_progress
from src.data.loader import BS, financial_observation_cache
from src.data.loader.financial_data import frozen_financial_replay
from src.ops.maintenance_stages import rebuild_data_block as rebuild_block
from src.data.util import DataBlock
from src.proj import Dates, MACHINE, PATH
from src.proj.db.io.output_lock import output_lock
from src.res.factor.calculator import FactorCalculator

__all__ = ['run']

_REVISION = 'financial_pit_600816_v1'
_SECID = 600816
_FRAMES: tuple[Literal['fit', 'predict'], ...] = ('fit', 'predict')
_AUGMENT_INPUTS = {
    'cfev_augment': ('cfev', 'cfev_rank3y', 'cfev_stability'),
    'valuation_augment': ('btop_augment', 'etop_augment', 'cfev_augment'),
}

# Frozen old/new valuation replay for this exact filing. Each interval is inclusive
# on the exchange calendar. The two cross-sectional factors share the eligibility
# dates where 600816 can transmit a CFEV input change to the rest of the universe.
_DIRECT = ('ebitev_ttm', 'ebitdaev_ttm', 'cfev', 'cfev_ttm')
_DIRECT_SPAN = ((20200601, 20210429),)
_AUGMENT_SPANS = ((20200601, 20210429), (20210831, 20220429), (20220831, 20230427))
_SPANS = {
    'ebitev_ttm_rank1y': (
        (20200601, 20210429), (20210506, 20210507), (20210511, 20210512),
        (20210526, 20210607), (20210609, 20210716), (20210726, 20210726),
        (20210806, 20210812), (20210823, 20210824), (20210830, 20210830),
        (20210901, 20211029), (20211102, 20211110), (20211112, 20211116),
        (20211119, 20211124), (20211126, 20211208), (20211210, 20220517),
    ),
    'ebitev_ttm_rank3y': (
        (20200601, 20210514), (20210518, 20210520), (20210525, 20210716),
        (20210726, 20220830), (20221010, 20230508), (20230602, 20230727),
        (20230828, 20231030), (20231130, 20231204), (20231206, 20240124),
        (20240129, 20240424),
    ),
    'ebitdaev_ttm_rank1y': (
        (20200601, 20210514), (20210518, 20210520), (20210525, 20210716),
        (20210726, 20210727), (20210806, 20210812), (20210823, 20210824),
        (20210830, 20210830), (20210901, 20220517),
    ),
    'ebitdaev_ttm_rank3y': (
        (20200601, 20210514), (20210518, 20210520), (20210525, 20210716),
        (20210726, 20220830), (20221010, 20230425), (20230428, 20230727),
        (20230828, 20231103), (20231107, 20240424),
    ),
    'cfev_rank1y': (
        (20200601, 20210514), (20210518, 20210520), (20210525, 20210716),
        (20210726, 20220517),
    ),
    'cfev_rank3y': (
        (20200601, 20210514), (20210518, 20210520), (20210525, 20210716),
        (20210726, 20220314), (20220316, 20231103), (20231107, 20240515),
    ),
    'cfev_ttm_rank1y': (
        (20200601, 20210514), (20210518, 20210520), (20210525, 20210716),
        (20210726, 20220517),
    ),
    'cfev_ttm_rank3y': (
        (20200601, 20210514), (20210518, 20210520), (20210525, 20210716),
        (20210726, 20231103), (20231107, 20240515),
    ),
    'cfev_stability': (
        (20200601, 20240515),
    ),
}


def _freeze(guard, factors):
    spans = dict.fromkeys(_DIRECT, _DIRECT_SPAN) | _SPANS | dict.fromkeys(_AUGMENT_INPUTS, _AUGMENT_SPANS)
    values = {}
    statistics = {}
    for name, factor in factors.items():
        guard(stage='direct', item=f'inventory/{name}')
        eligible = {int(day) for first, last in spans[name] for day in Dates(first, last)}
        values[name] = sorted(eligible.intersection(map(int, factor.stored_dates())))
        statistics[name] = {period: sorted(set(values[name]).intersection(map(int, days)))
                            for period, days in factor.stats_stored_dates().items()}
    affected = {day for dates in values.values() for day in dates}
    blocks = {}
    for frame in _FRAMES:
        guard(stage='direct', item=f'inventory/{frame}/value')
        with DataBlock.preprocess_lock('value', frame):
            blocks[frame] = sorted(affected.intersection(map(int, DataBlock.preprocess_dates('value', frame))))
    return {'values': values, 'statistics': statistics, 'blocks': blocks}


def _same(previous, current):
    try:
        pd.testing.assert_series_equal(previous.sort_index(), current.sort_index(), check_exact=True,
                                       check_dtype=False)
    except AssertionError:
        return False
    return True


def _repair_value(ledger, factor, day, *, cross_section):
    name = factor.factor_name
    result = factor.validate_value(factor(day), day, strict=True)
    path = factor.target_path(day)
    with output_lock(path):
        if not path.is_file():
            raise FileNotFoundError(path)
        original = factor.load_factor(day)
        previous = original.set_index('secid')[name]
        current = result.set_index('secid')[name]
        if cross_section:
            if _same(previous, current):
                return
        else:
            selected = [_SECID]
            if _same(previous.reindex(selected), current.reindex(selected)):
                return
            if _SECID in previous.index:
                result = original.copy()
                result.loc[result.secid.eq(_SECID), name] = current.reindex(selected).iloc[0]
            else:
                result = pd.concat([original, result.loc[result.secid.eq(_SECID)]], ignore_index=True)
        result = factor.validate_value(result, day, strict=True)
        ledger.publish(result, factor.db_src, factor.db_key, day, guard=False)


def _values(ledger, guard, targets, factors):
    items = sorted((day, name) for name, dates in targets.items() for day in dates)
    done = ledger.receipts('values')
    completed = sum(f'{name}/{day}' in done for day, name in items)
    show_progress(guard, 'factor_values', completed, len(items), 'factor_dates')
    for day, group in groupby(items, key=lambda item: item[0]):
        with financial_observation_cache():
            for _, name in group:
                item = f'{name}/{day}'
                if item in done:
                    continue
                guard(item=item)
                inputs = _AUGMENT_INPUTS.get(name, ())
                if inputs:
                    cfev = factors['cfev']
                    if not cfev.target_path(day).is_file():
                        return False
                    eligible = cfev.load_factor(day).set_index('secid')['cfev'].gt(0).get(_SECID, False)
                    if not eligible:
                        ledger.mark('values', item, False)
                        completed += 1
                        show_progress(guard, 'factor_values', completed, len(items), 'factor_dates', last_completed=item)
                        continue
                for input_name in inputs:
                    source = FactorCalculator.get(input_name)
                    if not source.target_path(day).is_file() or source.load_factor(day).empty:
                        return False
                _repair_value(ledger, factors[name], day, cross_section=name in _AUGMENT_INPUTS)
                ledger.mark('values', item)
                completed += 1
                show_progress(guard, 'factor_values', completed, len(items), 'factor_dates', last_completed=item)
                progress(guard, completed, f'{completed}/{len(items)} factor dates verified')
    return True


def _statistics(ledger, guard, targets, factors):
    done = 0
    for name, periods in targets.items():
        for period in ('daily', 'weekly'):
            for batch in batched(periods[period], 20):
                item = f'{name}/{period}/{batch[0]}-{batch[-1]}'
                if ledger.read('statistics', item):
                    done += len(batch)
                    continue
                guard(item=item)
                factors[name].update_periodic_stats(period, batch, overwrite=True, log_success=False,
                                                     require_complete=True, save=partial(ledger.publish, guard=False))
                ledger.mark('statistics', item)
                done += len(batch)
                progress(guard, done, f'{done} factor statistic dates verified')
    return True


def _execute(db, guard, reserve):
    plan = Repair(db, guard, reserve, revision=_REVISION)
    factors = {name: FactorCalculator.get(name) for name in (*_DIRECT, *_SPANS, *_AUGMENT_INPUTS)}
    manifest = plan.read('scope', 'manifest')
    if manifest is None:
        guard(stage='direct', item='verify reviewed filing')
        cash = BS.acc('money_cap', 20200430, lastn=4)['money_cap']
        if cash.get((_SECID, 20191231)) != 222211158.60:
            return 'waiting on data', 'reviewed 600816 balance row is unavailable'
        manifest = _freeze(guard, factors)
        plan.mark('scope', 'manifest', manifest)
    count = sum(map(len, manifest['values'].values()))
    if not count:
        return 'complete', 'no work: no stored 600816 targets'

    def stage_ledger(name):
        revision = namespace(guard, name, _REVISION)
        return Repair(db, guard, reserve, revision=revision, scoped=revision != _REVISION)

    def run_stage(name, execute):
        ledger = stage_ledger(name)

        def finish():
            if not execute(ledger):
                return False
            ledger.mark('complete', name)
            return True

        return stage(guard, name, name, _REVISION, lambda: ledger.read('complete', name), finish)

    phases = {'direct': _DIRECT, 'rolling': tuple(_SPANS), 'cfev_augment': ('cfev_augment',),
              'valuation_augment': ('valuation_augment',)}
    for name, names in phases.items():
        targets = {factor: manifest['values'][factor] for factor in names}
        if not run_stage(name, lambda ledger: _values(ledger, guard, targets, factors)):
            return 'waiting on data', f'{name} is missing a stored input'
    statistics = manifest['statistics'].copy()
    for name in _AUGMENT_INPUTS:
        receipts = stage_ledger(name).receipts('values')
        statistics[name] = {period: [day for day in days if receipts.get(f'{name}/{day}') is True]
                            for period, days in statistics[name].items()}
    if not run_stage('statistics', lambda ledger: _statistics(ledger, guard, statistics, factors)):
        return 'waiting on data', 'statistics'
    for frame in _FRAMES:
        dates = set(manifest['blocks'][frame])

        def repair_block(ledger, frame: Literal['fit', 'predict'] = frame, dates=dates):
            return rebuild_block(ledger, ledger.revision, frame, 'value', repair_dates=dates)

        if not run_stage(f'blocks/{frame}', repair_block):
            return 'waiting on data', f'{frame}/value changed during publication'
    return 'complete', f'600816 verified {count} stored factor dates'


@frozen_financial_replay()
def run(guard, _slot: float) -> tuple[str, str]:
    """Resume the independent 600816 factor and DataBlock repair."""
    root = PATH.local / MACHINE.name / _REVISION
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / 'progress.sqlite')) as db:
        return _execute(db, guard, disk_reserve_gib() * (1 << 30))
