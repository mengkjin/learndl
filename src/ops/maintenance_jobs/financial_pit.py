"""Repair persisted outputs affected by the 920985 indicator restatement."""
from __future__ import annotations

from contextlib import closing
from functools import partial
from itertools import batched
import sqlite3
from typing import Literal, TypedDict

import numpy as np

from src.ops.maintenance_stages import namespace, progress, stage
from src.ops.nightly_factor_repair import Repair
from src.ops.nightly_maintenance import disk_reserve_gib
from src.ops.scheduling.data_maintenance import show_progress
from src.data.loader import INDI
from src.data.loader.financial_data import frozen_financial_replay
from src.ops.maintenance_stages import rebuild_data_block as rebuild_block
from src.data.util import DataBlock
from src.proj import CALENDAR, DB, MACHINE, PATH
from src.proj.db.io.output_lock import output_lock
from src.res.factor.calculator import FactorCalculator
from src.res.factor.risk.cne5 import TuShareCNE5_Calculator

__all__ = ['run']

_REVISION = 'financial_pit_920985_v1'
_PERIOD = 20250630
_FIRST = 20250829
_AUDIT_END = 20261207
_FIELDS = ['longdeb_to_debt', 'debt_to_eqt', 'bps', 'debt_to_assets', 'assets_to_eqt']
_FACTORS = ('liab_equ', 'liab_ta', 'ta_equ')
_FRAMES: tuple[Literal['fit', 'predict'], ...] = ('fit', 'predict')


class _Manifest(TypedDict):
    end: int
    values: dict[str, list[int]]
    statistics: dict[str, dict[str, list[int]]]
    exposures: list[int]
    blocks: list[str]


def _last_exposure_date() -> int:
    """End the replay before a later, complete and unambiguous report takes over."""
    for period in CALENDAR.qe_within(20250930, _AUDIT_END):
        frame = INDI.get(int(period), 'indicator')
        if not {'secid', 'ann_date', *_FIELDS}.issubset(frame.columns):
            continue
        rows = frame.loc[frame.secid.eq(920985), ['ann_date', *_FIELDS]].drop_duplicates()
        if len(rows) == 1 and rows.ann_date.notna().all() and np.isfinite(rows[_FIELDS].to_numpy(dtype=float)).all():
            announcement = int(rows.ann_date.iloc[0])
            if _FIRST < announcement <= _AUDIT_END:
                return CALENDAR.cd(announcement, -1)
    return _AUDIT_END


def _repair_dates(ledger, guard, name, dates, repair_date):
    done = ledger.receipts(name, exclude='complete')
    completed = sum(str(day) in done for day in dates)
    show_progress(guard, name, completed, len(dates), 'dates')
    for day in dates:
        if str(day) in done:
            continue
        guard(stage=name, item=str(day))
        repair_date(day)
        ledger.mark(name, str(day))
        completed += 1
        show_progress(guard, name, completed, len(dates), 'dates', last_completed=str(day))
        progress(guard, completed, f'{completed}/{len(dates)} {name} dates persisted')
    ledger.mark(name, 'complete')


def _publish(ledger, frame, src, key, day):
    if frame.empty:
        raise ValueError(f'Empty repair output {src}/{key}/{day}')
    with output_lock(DB.path(src, key, day)):
        ledger.publish(frame, src, key, day, guard=False)


def _model_dates(keys, first, last=None):
    return sorted({int(day) for key in keys for day in DB.dates('models', f'tushare_cne5_{key}')
                   if first <= day and (last is None or day <= last)})


def _execute(db, guard, reserve):
    plan = Repair(db, guard, reserve, revision=_REVISION)
    manifest: _Manifest | None = plan.read('scope', 'manifest')
    if manifest is None:
        guard(stage='values', item='verify source filing')
        for field in _FIELDS:
            observations = INDI.acc(field, _FIRST, lastn=3)
            if not np.isfinite(observations[field].get((920985, _PERIOD), np.nan)):
                return 'waiting on data', f'920985 original 2025-06-30 {field} cannot yet be reconciled'
        end = _last_exposure_date()
        factors = {name: FactorCalculator.get(name) for name in _FACTORS}
        value_dates = {name: list(map(int, factor.stored_dates(start=_FIRST, end=end)))
                  for name, factor in factors.items()}
        statistic_dates = {name: {period: sorted(set(map(int, dates)) & set(value_dates[name]))
                             for period, dates in factor.stats_stored_dates().items()}
                      for name, factor in factors.items()}
        exposures = _model_dates(('exp',), _FIRST, end)
        blocks = [f'{frame}/{key}' for frame in _FRAMES for key in ('quality', 'style')
                  if (any(value_dates.values()) if key == 'quality' else exposures)
                  and DataBlock.path_preprocess(key, frame).exists()]
        manifest = _Manifest(end=end, values=value_dates, statistics=statistic_dates, exposures=exposures, blocks=blocks)
        plan.mark('scope', 'manifest', dict(manifest))

    def stage_ledger(name):
        revision = namespace(guard, name, _REVISION)
        return Repair(db, guard, reserve, revision=revision, scoped=revision != _REVISION)

    def run_stage(name, execute):
        ledger = stage_ledger(name)
        return stage(guard, name, name, _REVISION, lambda: ledger.read(name, 'complete'),
                     partial(execute, ledger))

    factors = {name: FactorCalculator.get(name) for name in _FACTORS}
    model = TuShareCNE5_Calculator()

    def values(ledger):
        days = sorted({day for dates in manifest['values'].values() for day in dates})
        dates = {name: set(days) for name, days in manifest['values'].items()}

        def publish(day):
            for name, factor in factors.items():
                if day in dates[name]:
                    frame = factor.validate_value(factor(day), day, strict=True)
                    _publish(ledger, frame, factor.db_src, factor.db_key, day)

        _repair_dates(ledger, guard, 'values', days, publish)

    def statistics(ledger):
        for name, factor in factors.items():
            for period in ('daily', 'weekly'):
                for batch in batched(manifest['statistics'][name][period], 20):
                    item = f'{name}/{period}/{batch[0]}-{batch[-1]}'
                    if ledger.read('statistics', item):
                        continue
                    guard(stage='statistics', item=item)
                    factor.update_periodic_stats(period, batch, overwrite=True, log_success=False,
                                                 require_complete=True, save=partial(ledger.publish, guard=False))
                    ledger.mark('statistics', item)
                    progress(guard, len(ledger.receipts('statistics')), f'Last completed {item}')
        ledger.mark('statistics', 'complete')

    def exposure(ledger):
        def publish(day):
            frame = DB.load('models', 'tushare_cne5_exp', day).set_index('secid')
            leverage = model.calc_leverage(day).fillna(0)
            if not frame.index.isin(leverage.index).all():
                raise ValueError(f'CNE5 leverage universe mismatch at {day}')
            frame['leverage'] = leverage.reindex(frame.index)
            _publish(ledger, frame, 'models', 'tushare_cne5_exp', day)

        _repair_dates(ledger, guard, 'exposure', manifest['exposures'], publish)

    def regression(ledger):
        def publish(day):
            coef, resid = model.calc_model(day)
            _publish(ledger, coef, 'models', 'tushare_cne5_coef', day)
            _publish(ledger, resid, 'models', 'tushare_cne5_res', day)

        dates = ledger.read('regression', 'targets')
        if dates is None:
            stored = set(_model_dates(('coef', 'res'), _FIRST))
            dates = sorted({CALENDAR.td(day, 1).as_int() for day in manifest['exposures']} & stored)
            ledger.mark('regression', 'targets', dates)
        _repair_dates(ledger, guard, 'regression', dates, publish)

    def risk(ledger):
        days = ledger.read('risk', 'targets')
        if days is None:
            regressions = stage_ledger('regression').read('regression', 'targets')
            if regressions is None:
                raise RuntimeError('Regression stage has no frozen target dates')
            days = _model_dates(('cov', 'spec'), regressions[0]) if regressions else []
            # Capture stored outputs after regression is repaired. Future daily
            # risk runs will already consume the corrected regression history.
            affected = set(regressions)
            days = [day for day in days if affected.intersection(map(int, CALENDAR.trailing(day, 504, 'td')))]
            ledger.mark('risk', 'targets', days)

        def publish(day):
            _publish(ledger, model.calc_common_risk(day), 'models', 'tushare_cne5_cov', day)
            _publish(ledger, model.calc_specific_risk(day), 'models', 'tushare_cne5_spec', day)

        _repair_dates(ledger, guard, 'risk', days, publish)

    for name, execute in [('values', values), ('statistics', statistics), ('exposure', exposure),
                          ('regression', regression), ('risk', risk)]:
        if not run_stage(name, execute):
            return 'waiting on data', name

    def publish_block(ledger, name, frame, key):
        if f'{frame}/{key}' in manifest['blocks']:
            if not rebuild_block(ledger, ledger.revision, frame, key, repair_bounds=(_FIRST, manifest['end'])):
                return False
        ledger.mark(name, 'complete')
        return True

    for frame in _FRAMES:
        for key in ('quality', 'style'):
            name = f'blocks/{frame}/{key}'
            if not run_stage(name, partial(publish_block, name=name, frame=frame, key=key)):
                return 'waiting on data', name
    return 'complete', f'920985 repaired through {manifest["end"]}'


@frozen_financial_replay()
def run(guard, _slot: float) -> tuple[str, str]:
    """Resume the scoped financial indicator and CNE5 repair."""
    root = PATH.local / MACHINE.name / _REVISION
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / 'progress.sqlite')) as db:
        return _execute(db, guard, disk_reserve_gib() * (1 << 30))
