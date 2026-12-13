"""Reconcile existing financial outputs after source recovery, persisting only changed dates."""
from __future__ import annotations

from contextlib import closing
from functools import partial
from itertools import chain
import sqlite3
from typing import Literal

import numpy as np

from src.automation.maintenance_stages import namespace, progress, stage
from src.automation.nightly_factor_repair import Repair, _factor_groups, _INTRADAY, _stats
from src.automation.nightly_maintenance import disk_reserve_gib
from src.automation.scheduling.data_maintenance import show_progress
from src.data.download.tushare.basic.financial import fcfe_ready
from src.data.loader import DATAVENDOR, financial_observation_cache
from src.data.preprocess.nightly_rebuild import rebuild_block
from src.data.update.custom.labels import ClassicLabelsUpdater
from src.data.util import DataBlock
from src.proj import CALENDAR, DB, MACHINE, PATH
from src.res.factor.calculator import FactorCalculator
from src.res.factor.risk.cne5 import TuShareCNE5_Calculator
from .financial_indicators import _repair
from .financial_pit import _model_dates, _publish, _repair_dates

__all__ = ['run', 'recover_fcfe']

_REVISION = 'financial_replay_v1'
_FCFE = 'financial_fcfe_2026q3_v1'
_FRAMES: tuple[Literal['fit', 'predict'], ...] = ('fit', 'predict')
_ANNOUNCEMENTS = (
    'anndt_phigh', 'outperform_title', 'outperform_titlepct',
    'cov_inst_12m_anndt', 'rec_npro_6m_anndt', 'upnum_npro_6m_anndt', 'uppct_npro_6m_anndt',
)
_RESIDUALS = ['mom_aog', 'mom_aaa', *(f'exret_std{months}m' for months in (1, 2, 3, 6, 12))]
_INPUTS = {
    'btop_augment': ('btop', 'btop_rank3y', 'btop_stability'),
    'etop_augment': ('etop', 'etop_rank3y', 'etop_stability'),
    'cfev_augment': ('cfev', 'cfev_rank3y', 'cfev_stability'),
    'valuation_augment': ('btop_augment', 'etop_augment', 'cfev_augment'),
}


def _groups(recovery):
    base, first, second = _factor_groups()
    if recovery:
        return {'values': [n for n in base if n.startswith('fcfetop_')]}
    direct = (set(base) - set(_INTRADAY)) | set(_ANNOUNCEMENTS) | {'liab_equ', 'cfev_stability'}
    return {'values': sorted(direct - set(_RESIDUALS) - {'dtop_stability'}), 'residuals': _RESIDUALS,
            'components': list(first), 'composite': list(second)}


def _freeze(guard, recovery):
    # Strict cumulative inputs can change any historical window, even before
    # the first capped period. Compare existing values rather than rewriting ranges.
    groups = _groups(recovery)
    values = {}
    for name in chain.from_iterable(groups.values()):
        guard(stage='values', item=f'inventory/{name}')
        factor = FactorCalculator.get(name)
        start = 20261001 if recovery else None
        end = 20260930 if not recovery and name.startswith('fcfetop_') else None
        values[name] = list(map(int, factor.stored_dates(start=start, end=end)))
    return {'groups': groups, 'values': values}


def _compare(ledger, guard, names, values, factors):
    items = sorted((day, n) for n in names for day in values[n])
    done = ledger.receipts('values')
    count = sum(f'{n}/{day}' in done for day, n in items)
    show_progress(guard, 'factor_values', count, len(items), 'factor_dates')
    active = None
    with financial_observation_cache():
        for day, name in items:
            item = f'{name}/{day}'
            if item in done:
                continue
            guard(item=item)
            if active != day:
                DATAVENDOR.data_storage_control()
                active = day
            for source in _INPUTS.get(name, ()):
                if factors[source].load_factor(day).empty:
                    return False
            _repair(ledger, factors[name], day, None)
            count += 1
            show_progress(guard, 'factor_values', count, len(items), 'factor_dates', last_completed=item)
            progress(guard, count, f'{count}/{len(items)} factor dates compared')
    return True


def _risk_stages(guard, run_stage, ledger_for):
    model = TuShareCNE5_Calculator()
    first = model.START_DATE
    exposure = ledger_for('exposure')

    def update(day):
        frame = DB.load('models', 'tushare_cne5_exp', day).set_index('secid')
        changed = False
        for key in ('leverage', 'earnings_yield', 'growth'):
            guard(item=f'{day}/{key}')
            series = getattr(model, f'calc_{key}')(day).fillna(0)
            if not frame.index.isin(series.index).all():
                raise ValueError(f'CNE5 {key} universe mismatch at {day}')
            current = series.reindex(frame.index)
            if not np.array_equal(frame[key], current, equal_nan=True):
                frame[key] = current
                changed = True
        if changed:
            exposure.mark('exposure_writes', str(day))
            _publish(exposure, frame, 'models', 'tushare_cne5_exp', day)
        DATAVENDOR.data_storage_control()

    def dates(ledger, name, plan, publish):
        targets = ledger.read('scope', name)
        if targets is None:
            targets = plan()
            ledger.mark('scope', name, targets)
        _repair_dates(ledger, guard, name, targets, publish)

    run_stage('exposure', lambda ledger: dates(ledger, 'exposure', lambda: _model_dates(('exp',), first), update))
    changed = set(map(int, exposure.receipts('exposure_writes')))

    def regression_targets():
        stored = set(_model_dates(('coef', 'res'), first))
        return sorted({CALENDAR.td(day, 1).as_int() for day in changed} & stored)

    def regression(ledger, day):
        coef, resid = model.calc_model(day)
        _publish(ledger, coef, 'models', 'tushare_cne5_coef', day)
        _publish(ledger, resid, 'models', 'tushare_cne5_res', day)

    run_stage('regression', lambda ledger: dates(ledger, 'regression', regression_targets, partial(regression, ledger)))

    def risk_targets():
        regressions = ledger_for('regression').read('scope', 'regression')
        if not regressions:
            return []
        affected = set(regressions)
        return [day for day in _model_dates(('cov', 'spec'), regressions[0])
                if affected.intersection(map(int, CALENDAR.trailing(day, 504, 'td')))]

    def risk(ledger, day):
        _publish(ledger, model.calc_common_risk(day), 'models', 'tushare_cne5_cov', day)
        _publish(ledger, model.calc_specific_risk(day), 'models', 'tushare_cne5_spec', day)

    run_stage('risk', lambda ledger: dates(ledger, 'risk', risk_targets, partial(risk, ledger)))
    return changed


def _label_dates(regressions, days, lag, key):
    if not regressions:
        return []
    affected = {int(day) for offset in range(days + 1)
                for day in CALENDAR.offset(regressions, -offset - int(lag), 'td')}
    return sorted(affected.intersection(map(int, DB.dates('labels', key))))


def _labels(ledger, guard, regressions):
    """Update just the residual column using the production label's inclusive return window."""
    plan = ledger.read('scope', 'labels')
    if plan is None:
        plan = {}
        for days, lag in ClassicLabelsUpdater.LABEL_TYPES:
            if days >= 5:
                key = f'ret{days}' + ('_lag' if lag else '')
                guard(item=f'inventory/{key}')
                plan[key] = [days, lag, _label_dates(regressions, days, lag, key)]
        ledger.mark('scope', 'labels', plan)
    done = ledger.receipts('labels')
    total = sum(len(targets) for _, _, targets in plan.values())
    count = len(done)
    for key, (days, lag, targets) in plan.items():
        field = f'res_lag{int(lag)}_{days}'
        for day in targets:
            item = f'{key}/{day}'
            if item in done:
                continue
            guard(item=item)
            start = CALENDAR.td(day, int(lag)).as_int()
            end = CALENDAR.td(start, days).as_int()
            panel = DATAVENDOR.RISK.get_exret(start, end)
            if len(panel) != days + 1:
                return False
            frame = DB.load('labels', key, day)
            updated = frame.secid.map(panel.sum())
            if updated.isna().any():
                raise ValueError(f'{item}: incomplete residual universe')
            if not np.array_equal(frame[field], updated, equal_nan=True):
                ledger.mark('label_writes', item)
                frame[field] = updated
                _publish(ledger, frame, 'labels', key, day)
            ledger.mark('labels', item)
            count += 1
            show_progress(guard, 'labels', count, total, 'label_dates', last_completed=item)
            progress(guard, count, f'{count}/{total} residual labels verified')
    return True


def _execute(db, guard, reserve, revision):
    recovery = revision == _FCFE

    def ledger_for(name):
        version = namespace(guard, name, revision)
        return Repair(db, guard, reserve, revision=version, scoped=True)

    def run_stage(name, execute):
        ledger = ledger_for(name)

        def finish():
            if execute(ledger) is False:
                return False
            ledger.mark('complete', name)
            return True

        return stage(guard, name, name, revision, lambda: ledger.read('complete', name), finish)

    plan = ledger_for('values')
    manifest = plan.read('scope', 'manifest')
    if manifest is None:
        if recovery:
            current = DB.load('financial', 'indicator', 20260930, check_na_cols=False)
            if not fcfe_ready(current):
                return 'waiting on data', '2026Q3 FCFE provider coverage below 80%'
        manifest = _freeze(guard, recovery)
        plan.mark('scope', 'manifest', manifest)
    factors = {name: FactorCalculator.get(name) for name in manifest['values']}
    by_category: dict[str, set[int]] = {}
    if not recovery:
        by_category['style'] = _risk_stages(guard, run_stage, ledger_for)
        DATAVENDOR.RISK.clear_all()
        regressions = ledger_for('regression').read('scope', 'regression')
        if not run_stage('labels', lambda ledger: _labels(ledger, guard, regressions)):
            return 'waiting on data', 'incomplete residual return window'
        for item in ledger_for('labels').receipts('label_writes'):
            key, day = item.split('/')
            by_category.setdefault('y' if key.endswith('_lag') else 'y_lag0', set()).add(int(day))
    changed = {}
    for phase, names in manifest['groups'].items():
        if not run_stage(phase, lambda ledger: _compare(ledger, guard, names, manifest['values'], factors)):
            return 'waiting on data', f'{phase} missing stored input'
        writes = ledger_for(phase).receipts('writes')
        for name in names:
            changed[name] = [day for day in manifest['values'][name] if f'{name}/{day}' in writes]
    run_stage('statistics', lambda ledger: _stats(ledger, [factors[n] for n in changed if changed[n]], changed))
    for name, days in changed.items():
        by_category.setdefault(factors[name].category1, set()).update(days)

    def blocks(ledger):
        targets = ledger.read('scope', 'blocks')
        if targets is None:
            targets = {}
            for frame in _FRAMES:
                for key, selected in by_category.items():
                    if not selected:
                        continue
                    guard(item=f'inventory/{frame}/{key}')
                    with DataBlock.preprocess_lock(key, frame):
                        if DataBlock.path_preprocess(key, frame).exists():
                            targets[f'{frame}/{key}'] = sorted(selected.intersection(map(int, DataBlock.preprocess_dates(key, frame))))
            ledger.mark('scope', 'blocks', targets)
        for identity, days in targets.items():
            frame, key = identity.split('/')
            if frame not in ('fit', 'predict'):
                raise ValueError(identity)
            if not rebuild_block(ledger, ledger.revision, frame, key, repair_dates=set(days)):
                return False
        return True

    if not run_stage('datablocks', blocks):
        return 'waiting on data', 'live DataBlock updated during publication'
    return 'complete', f'{sum(map(len, changed.values()))} corrected factor dates and dependent outputs verified'


def _run(guard, revision):
    root = PATH.local / MACHINE.name / revision
    root.mkdir(parents=True, exist_ok=True)
    DATAVENDOR.clear_all()
    with closing(sqlite3.connect(root / 'progress.sqlite')) as db:
        return _execute(db, guard, disk_reserve_gib() * (1 << 30), revision)


def run(guard, _slot: float) -> tuple[str, str]:
    """Compare the stored financial factor universe after all older repairs finish."""
    return _run(guard, _REVISION)


def recover_fcfe(guard, _slot: float) -> tuple[str, str]:
    """Independently revisit the affected FCFE history after the supplier fills 2026Q3."""
    return _run(guard, _FCFE)
