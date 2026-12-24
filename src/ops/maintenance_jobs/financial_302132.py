"""Publish the measured historical FCFE corrections for the 302132 filing."""
from __future__ import annotations

from contextlib import closing
from math import isclose
import sqlite3
from typing import Literal

import pandas as pd

from src.ops.maintenance_stages import namespace, progress, stage
from src.ops.nightly_factor_repair import Repair, _stats
from src.ops.nightly_maintenance import disk_reserve_gib
from src.ops.scheduling.data_maintenance import show_progress
from src.data.loader import INDI
from src.data.loader.financial_data import frozen_financial_replay
from src.ops.maintenance_stages import rebuild_data_block as rebuild_block
from src.data.util import DataBlock
from src.proj import Logger, MACHINE, PATH
from src.proj.db.io.output_lock import output_lock
from src.res.factor.calculator import FactorCalculator

__all__ = ['run']

_REVISION = 'financial_pit_302132_v1'
_SECID = 302132
_FRAMES: tuple[Literal['fit', 'predict'], ...] = ('fit', 'predict')


def _same(value: float, expected: float | None) -> bool:
    return bool(pd.isna(value)) if expected is None else bool(value == expected)


def _publish_value(ledger: Repair, factor: FactorCalculator, day: int,
                   before: float | None, after: float | None) -> None:
    name = factor.factor_name
    path = factor.target_path(day)
    with output_lock(path):
        if not path.is_file():
            raise FileNotFoundError(path)
        original = factor.load_factor(day)
        target = original.secid.eq(_SECID)
        current = original.loc[target, name]
        if len(current) != 1:
            raise ValueError(f'{name}/{day}: expected one stored row for {_SECID}')
        value = current.iloc[0]
        if _same(value, after) or (after is not None and isclose(value, after, rel_tol=1e-12)):
            return
        if not _same(value, before):
            raise ValueError(f'{name}/{day}: stored value for {_SECID} changed after the replay audit')
        original.loc[target, name] = float('nan') if after is None else after
        ledger.publish(factor.validate_value(original, day, strict=True),
                       factor.db_src, factor.db_key, day, guard=False)


def _values(ledger, guard, values, factors):
    items = sorted((day, name, before, after) for name, targets in values.items()
                   for day, before, after in targets)
    receipts = ledger.receipts('values')
    completed = sum(f'{name}/{day}' in receipts for day, name, _, _ in items)
    show_progress(guard, 'factor_values', completed, len(items), 'factor_dates')
    for day, name, before, after in items:
        item = f'{name}/{day}'
        if item in receipts:
            continue
        guard(item=item)
        _publish_value(ledger, factors[name], day, before, after)
        ledger.mark('values', item)
        completed += 1
        show_progress(guard, 'factor_values', completed, len(items), 'factor_dates', last_completed=item)
        progress(guard, completed, f'{completed}/{len(items)} factor dates verified')
    return True


def _execute(db, guard, reserve):
    scope = Repair(db, guard, reserve, revision=_REVISION)
    manifest = scope.read('scope', 'manifest')
    if manifest is None:
        guard(stage='values', item='verify reviewed filing')
        key = _SECID, 20240630
        before = INDI.acc('fcfe', 20240828, lastn=4)['fcfe']
        announced = INDI.acc('fcfe', 20240829, lastn=4)['fcfe']
        if key in before.index or announced.get(key) != -85801602.4548:
            return 'waiting on data', 'reviewed 302132 FCFE is unavailable at its announcement'
        Logger.info('Verified 302132 FCFE on 20240829: -85801602.4548', vb_level=0)
        plan_path = PATH.resource / 'default_data' / 'maintenance' / f'{_REVISION}.json'
        if not plan_path.is_file():
            return 'waiting on data', f'302132 audited plan is unavailable: {plan_path.name}'
        audited = PATH.read_json(plan_path)
        expected = {f'fcfetop_{method}{suffix}' for method in ('qtr', 'ttm')
                    for suffix in ('', '_rank1y', '_rank3y')}
        if audited.keys() != expected or not all(audited.values()):
            raise ValueError('302132 replay plan must contain the six audited FCFE factors')
        values = {}
        for name, items in audited.items():
            guard(stage='values', item=f'inventory/{name}')
            factor = FactorCalculator.get(name)
            values[name] = [item for item in items if factor.target_path(item[0]).is_file()]
        if not any(values.values()):
            return 'waiting on data', 'No 302132 audited factor partitions are available on this host'
        changed_days = {day for targets in values.values() for day, _, _ in targets}
        blocks = {}
        for frame in _FRAMES:
            guard(stage='values', item=f'inventory/{frame}/value')
            with DataBlock.preprocess_lock('value', frame):
                blocks[frame] = sorted(changed_days.intersection(map(int, DataBlock.preprocess_dates('value', frame))))
        manifest = {'values': values, 'blocks': blocks}
        scope.mark('scope', 'manifest', manifest)
    values = manifest['values']
    factors = {name: FactorCalculator.get(name) for name in values}
    dates = {name: [day for day, _, _ in items] for name, items in values.items()}

    def run_stage(name, execute):
        revision = namespace(guard, name, _REVISION)
        ledger = Repair(db, guard, reserve, revision=revision, scoped=revision != _REVISION)

        def finish():
            if not execute(ledger):
                return False
            ledger.mark('complete', name)
            return True

        return stage(guard, name, name, _REVISION, lambda: ledger.read('complete', name), finish)

    def statistics(ledger):
        _stats(ledger, factors.values(), dates)
        return True

    run_stage('values', lambda ledger: _values(ledger, guard, values, factors))
    run_stage('statistics', statistics)
    for frame in _FRAMES:
        def repair_block(ledger, frame: Literal['fit', 'predict'] = frame):
            return rebuild_block(ledger, ledger.revision, frame, 'value',
                                 repair_dates=set(manifest['blocks'][frame]))

        if not run_stage(f'blocks/{frame}', repair_block):
            return 'waiting on data', f'{frame}/value changed during publication'
    return 'complete', f'302132 verified {sum(map(len, dates.values()))} stored factor dates'


@frozen_financial_replay()
def run(guard, _slot: float) -> tuple[str, str]:
    """Resume the independent 302132 factor, statistics and DataBlock repair."""
    root = PATH.local / MACHINE.name / _REVISION
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / 'progress.sqlite')) as db:
        return _execute(db, guard, disk_reserve_gib() * (1 << 30))
