"""Publish the standard stock and performance histories after financial replay."""
from __future__ import annotations

__all__ = ['build', 'verify', 'verify_stock']

import sqlite3
from contextlib import closing
from functools import partial
from typing import Literal

import numpy as np
import pandas as pd

from src.data.preprocess.factor_sequence import daily
from src.data.preprocess.factor_sequence.schema import FACTORS, KEYS
from src.data.util import DataBlock
from src.ops.maintenance_stages import namespace, progress, rebuild_data_block, stage
from src.ops.nightly_factor_repair import Repair
from src.ops.nightly_maintenance import disk_reserve_gib
from src.ops.scheduling.data_maintenance import checkpoint_item, show_progress
from src.proj import CALENDAR, DB, MACHINE, PATH
from src.proj.db.io.mmap import ArrayMemoryMap
from src.res.factor.calculator import FactorCalculator
from .citic_industry import EVENT, _verify

_REV = 'factorseq_stock_daily_v1'
_READY = 'factorseq_tracking_ready_v1'
_FRAMES: tuple[Literal['fit', 'predict'], ...] = ('fit', 'predict')
_NAMES = tuple(f.lstrip('+-') for f in FACTORS if f != 'risk_beta')  # One CNE5 partition for both.


def _sources(ledger: Repair, through: int, *, allow_repair: bool = True) -> bool:
    days = CALENDAR.range(daily.START, through, 'td')
    for done, date in enumerate(days, 1):
        day = int(date)
        checkpoint_item(ledger.guard, str(day))
        receipt = ledger.read('sources', str(day))
        if not receipt or receipt['files'] != daily.partition_stamps(day):
            fixed = []
            for name in _NAMES:
                try:
                    daily.read_partition(name, day)
                except (FileNotFoundError, ValueError, OSError):
                    if not allow_repair or name in daily.CNE:
                        source = 'CNE5' if name in daily.CNE else 'factor'
                        raise FileNotFoundError(f'Invalid {source} source partition {name}@{day}')
                    # The calculator takes its ordinary publication lock and revalidates the output.
                    calc = FactorCalculator.get(name)
                    if not calc.calc_and_deploy(day, strict_validation=False, overwrite=True):
                        raise ValueError(f'Cannot restore {name}@{day}')
                    daily.read_partition(name, day)
                    fixed.append(name)
            ledger.mark('sources', str(day), {'files': daily.partition_stamps(day), 'repaired': fixed})
        if done % 20 == 0 or done == len(days):
            show_progress(ledger.guard, 'sources', done, len(days), 'dates', last_completed=str(day))
            progress(ledger.guard, done, f'{done}/{len(days)} source dates checked through {day}')
    ledger.mark('sources', 'complete', {'through': through})
    return True


def _inspect(frame: Literal['fit', 'predict'], key: str) -> tuple[np.ndarray, np.ndarray]:
    path = DataBlock.path_preprocess(key, frame)
    idx = ArrayMemoryMap.load(path, values=False, index=True)['index']
    dates = idx['date']
    values = np.asarray(ArrayMemoryMap(path).view())
    rows = len(idx['secid']) if key == 'factorseq' else 1
    if (not len(dates) or not rows or list(idx['feature']) != daily.features(key)
            or values.shape != (rows, len(dates), 1, len(daily.features(key)))
            or not np.array_equal(dates, CALENDAR.range(int(dates[0]), int(dates[-1]), 'td'))):
        raise ValueError(f'Invalid published {frame}/{key}')
    if frame == 'fit' and dates[0] != CALENDAR.range(daily.START, int(dates[0]), 'td')[0]:
        raise ValueError(f'Incomplete history for {key}')
    if key == 'factormarket' and frame == 'fit':
        col = daily.features(key).index(EVENT)
        flags = pd.Series(values[0, :, 0, col], index=dates).where(values[0, :, 0, col + 1] == 1)
        raw = DB.load('market_factor', EVENT).set_index('date').sort_index()
        original = raw[EVENT]
        if 'source_valid' in raw:
            original = original.where(raw.source_valid.eq(1))
        if _verify(flags) != _verify(original):
            raise ValueError('Published high-level switches differ from verified events')
    return dates, values


def _check(ledger: Repair, keys: tuple[str, ...], through: int) -> bool:
    spans = {}
    for key in keys:
        checkpoint_item(ledger.guard, key)
        fit, left = _inspect('fit', key)
        predict, right = _inspect('predict', key)
        common, i, j = np.intersect1d(fit, predict, return_indices=True)
        if len(common) < 60 or predict[-1] < through or fit[-1] < CALENDAR.td(through, -10).td:
            return False
        if key == 'factorseq':
            # New listings can extend the prediction axis before weekly fit publication.
            def ids(frame):
                path = DataBlock.path_preprocess(key, frame)
                return ArrayMemoryMap.load(path, values=False, index=True)['index']['secid']
            shared, a, b = np.intersect1d(ids('fit'), ids('predict'), return_indices=True)
            if not len(shared):
                raise ValueError('Disjoint stock grids')
        else:
            a = b = np.array([0])
        for x, y in zip(i, j):
            if not np.allclose(left[a, x], right[b, y], atol=1e-6, equal_nan=True):
                raise ValueError(f'{key} fit/predict mismatch on {fit[x]}')
        spans[key] = {'fit': int(fit[-1]), 'predict': int(predict[-1]), 'overlap': len(common)}
    ledger.mark('verify', 'complete', spans)
    return True


def _run(guard, revision: str, keys: tuple[str, ...], *, allow_repair: bool = True) -> tuple[str, str]:
    root = PATH.local / MACHINE.name / revision
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / 'progress.sqlite')) as db:
        reserve = disk_reserve_gib() * (1 << 30)

        def scoped(name):
            return Repair(db, guard, reserve, revision=namespace(guard, name, revision), scoped=True)

        plan = scoped('verify')
        scope = plan.read('run', 'scope')
        if not scope:
            scope = {'end': int(CALENDAR.updated())}
            plan.mark('run', 'scope', scope)
        through = scope['end']
        try:
            if revision == _REV:
                inputs = scoped('sources')
                if not stage(guard, 'sources', 'sources', revision, partial(inputs.read, 'sources', 'complete'),
                             partial(_sources, inputs, through, allow_repair=allow_repair)):
                    return 'waiting on data', 'Factor inputs pending'
                for frame in _FRAMES:
                    for key in keys:
                        name = f'blocks/{frame}/{key}'
                        ledger = scoped(name)
                        path = DataBlock.path_preprocess(key, frame)
                        if not stage(guard, name, name, revision,
                                     lambda: path.is_dir() and ledger.read(f'{ledger.revision}_block', f'{frame}/{key}'),
                                     partial(rebuild_data_block, ledger, ledger.revision, frame, key)):
                            return 'waiting on data', f'{name} publication pending'
            if not stage(guard, 'verify', 'verify', revision, partial(plan.read, 'verify', 'complete'),
                         partial(_check, plan, keys, through)):
                return 'waiting on data', f'Waiting for fit/predict coverage through {through}'
        except FileNotFoundError as exc:
            return 'waiting on data', str(exc)
        return 'complete', f'Verified standard blocks {plan.read("verify", "complete")}'


def build(guard, _slot: float, *, allow_repair: bool = True) -> tuple[str, str]:
    result = _run(guard, _REV, KEYS[:2], allow_repair=allow_repair)
    if not allow_repair and result[0] == 'complete':
        from src.ops.financial_replay_review import require_review

        require_review(guard)
    return result


def verify(guard, _slot: float) -> tuple[str, str]:
    # The stock parent already confirmed factorseq and factorperf for this publication.
    return _run(guard, _READY, KEYS[2:], allow_repair=False)


def verify_stock(guard, _slot: float) -> tuple[str, str]:
    """Verify published stock sequence blocks without rebuilding them."""
    return _run(guard, 'factorseq_stock_reviewed_v4', KEYS[:2], allow_repair=False)
