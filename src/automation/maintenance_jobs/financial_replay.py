"""Reconcile existing financial outputs after source recovery, persisting only changed dates."""
from __future__ import annotations

from contextlib import closing
from itertools import chain
import json
import sqlite3
from typing import Literal

import numpy as np

from src.automation.maintenance_stages import bounds, namespace, progress, receipt_revisions, stage, stat_receipt_dates
from src.automation.nightly_factor_repair import Repair, _factor_groups, _INTRADAY, _stats
from src.automation.nightly_maintenance import disk_reserve_gib
from src.automation.scheduling.data_maintenance import show_progress
from src.data.download.tushare.basic.financial import fcfe_ready
from src.data.loader import DATAVENDOR, financial_observation_cache
from src.automation.maintenance_stages import rebuild_data_block as rebuild_block
from src.data.update.custom.labels import ClassicLabelsUpdater
from src.data.util import DataBlock
from src.proj import CALENDAR, DB, Logger, MACHINE, PATH
from src.res.factor.calculator import FactorCalculator
from src.res.factor.risk.cne5 import TuShareCNE5_Calculator
from .financial_indicators import _repair
from .financial_pit import _model_dates, _publish, _repair_dates

__all__ = ['run', 'recover_fcfe', 'replay_reviewed_disclosures']

_REVISION = 'financial_replay_v1'
_FCFE = 'financial_fcfe_2026q3_v1'
_REVIEWED_DISCLOSURES = 'financial_reviewed_disclosures_20261214_v1'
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


def _formula_pending(guard, recovery):
    """Carry outstanding v2 work, using the extension's own inventory when available."""
    first, last = bounds(guard, 0, 99991231)
    path = PATH.local / MACHINE.name / 'stock_factor_formulas_v1' / 'progress-v2.sqlite'
    stats, blocks = {}, {}
    if not path.is_file():
        return stats, blocks
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        def read(key, item):
            row = db.execute('SELECT value FROM checkpoints WHERE stage=? AND item=?', (key, item)).fetchone()
            return json.loads(row[0]) if row else None

        suffix = f'/{first}-{last}'
        extension = read('run', 'factors' + suffix)
        if extension is None and read('run', 'complete'):
            return stats, blocks
        plans = extension if extension is not None else read('run', 'factors') or {}
        catalog = read('run', 'blocks' + suffix) if extension is not None else None
        pending_blocks = [(frame, key) for frame, key in (catalog or read('run', 'blocks') or {}).get('targets', [])
                          if extension is not None or not read('stage_complete', f'{frame}/{key}')]
        finished = extension is None and read('stage_complete', 'statistics')
        for name, dates in plans.items():
            selected = {day for day in dates if first <= day <= last
                        and (name.startswith('fcfetop_') and day >= 20261001) == recovery}
            if not selected:
                continue
            guard(stage='values', item=f'carry/{name}')
            factor = FactorCalculator.get(name)
            if not finished:
                for period, stored in factor.stats_stored_dates().items():
                    done = (stat_receipt_dates(db, [('stats', 'stats-plan', name)], name, period)
                            if extension is None else set())
                    missing = sorted(selected.intersection(map(int, stored)) - done)
                    if missing:
                        stats.setdefault(name, {})[period] = missing
            for frame, key in pending_blocks:
                if factor.category1 == key:
                    blocks.setdefault(f'{frame}/{key}', set()).update(selected)
    return stats, {key: sorted(days) for key, days in blocks.items()}


def _freeze(guard, recovery, *, reviewed_disclosures=False):
    # Strict cumulative inputs can change any historical window, even before
    # the first capped period. Compare existing values rather than rewriting ranges.
    groups = ({'values': ['liab_equ', 'liab_ta', 'ta_equ'], 'residuals': _RESIDUALS}
              if reviewed_disclosures else _groups(recovery))
    values = {}
    first, last = bounds(guard, None, None)
    for name in chain.from_iterable(groups.values()):
        guard(stage='values', item=f'inventory/{name}')
        factor = FactorCalculator.get(name)
        start = max(first or 0, 20261001) if recovery else first
        end = min(last or 99991231, 20260930) if not recovery and name.startswith('fcfetop_') else last
        values[name] = ([] if start and end and start > end else
                        list(map(int, factor.stored_dates(start=start, end=end))))
    stats, blocks = ({}, {}) if reviewed_disclosures else _formula_pending(guard, recovery)
    return {'groups': groups, 'values': values, 'pending_stats': stats, 'pending_blocks': blocks}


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
    writes = ledger.receipts('writes')
    totals = {key: sum(row.get(key, 0) for row in writes.values() if isinstance(row, dict))
              for key in ('missing', 'filled', 'revised')}
    detail = (f'{count} factor dates compared, {len(writes)} changed. Stock values newly missing '
              f'{totals["missing"]}, filled {totals["filled"]}, revised {totals["revised"]}')
    Logger.info(detail, vb_level=0)
    progress(guard, count, detail)
    return True


def _prior_risk(ledger, *, inherit_legacy=True) -> tuple[list[int], list[int]]:
    """Recover the predecessor's publications and earlier replay scopes."""
    def dates(db, name):
        rows = db.execute('SELECT item FROM checkpoints WHERE stage=? OR stage LIKE ?', (name, f'%/{name}'))
        return {int(day) for (day,) in rows if day.isdecimal() and len(day) == 8}

    exposures = dates(ledger.db, 'exposure_writes')
    regressions = dates(ledger.db, 'regression_done')
    path = PATH.local / MACHINE.name / 'financial_pit_920985_v1' / 'progress.sqlite'
    if inherit_legacy and path.is_file():
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            published = dates(db, 'exposure')
            exposures.update(published)
            # The predecessor wrote dates in order, with no intent before the
            # replace. Only its first unreceipted date could already be on disk.
            row = db.execute("SELECT value FROM checkpoints WHERE stage='scope' AND item='manifest'").fetchone()
            if row:
                for day in json.loads(row[0]).get('exposures', []):
                    if day not in published:
                        exposures.add(day)
                        break
            regressions.update(dates(db, 'regression'))
    # A newer unfinished pair overrides even an older successful regression.
    for day, in ledger.db.execute(
        "SELECT item FROM checkpoints WHERE stage LIKE '%/regression_writes' OR stage LIKE '%/regression_done' "
        "GROUP BY item HAVING max(CASE WHEN stage LIKE '%/regression_writes' THEN rowid ELSE 0 END) "
        "> max(CASE WHEN stage LIKE '%/regression_done' THEN rowid ELSE 0 END)"
    ):
        regressions.discard(int(day))
        exposures.add(CALENDAR.td(int(day), -1).as_int())
    return sorted(exposures), sorted(regressions)


def _risk_stages(guard, run_stage, ledger_for, *, inherit_legacy=True):
    """Replay exposures and next-session regressions in causal date order."""
    model = TuShareCNE5_Calculator()
    start, last = bounds(guard, model.START_DATE, None)
    first = max(start, model.START_DATE)
    exposure = ledger_for('exposure')

    def inventory(keys, since):
        if last is None:
            return _model_dates(keys, since)
        return _model_dates(keys, since, last)

    def replay(ledger):
        scope = ledger.read('scope', 'chronology')
        if scope is None:
            prior, inherited = _prior_risk(ledger, inherit_legacy=inherit_legacy)
            scope = {'exposures': inventory(('exp',), first),
                     'regressions': inventory(('coef', 'res'), first),
                     'prior': prior, 'inherited': inherited}
            ledger.mark('scope', 'chronology', scope)
        stored = set(scope['regressions'])
        prior = set(scope['prior'])
        # A write intent survives interruption between either atomic replace
        # and its date receipt. Never use already-overwritten data as baseline.
        changed = set(scope['exposures']).intersection(map(int, ledger.receipts('exposure_writes')))
        regressions = set(scope['inherited']) | set(map(int, ledger.receipts('regression_done')))
        DATAVENDOR.RISK.clear_all()

        def regress(following):
            guard(item=f'{following}/regression')
            coef, resid = model.calc_model(following)
            ledger.mark('regression_writes', str(following))
            _publish(ledger, coef, 'models', 'tushare_cne5_coef', following)
            _publish(ledger, resid, 'models', 'tushare_cne5_res', following)
            ledger.mark('regression_done', str(following))
            regressions.add(following)

        # An extension can start on the session immediately after a changed
        # exposure. Only its regression belongs to this new interval.
        if stored:
            boundary = min(stored)
            previous = CALENDAR.td(boundary, -1).as_int()
            if previous < first and previous in prior and boundary not in scope['inherited']:
                _repair_dates(ledger, guard, 'boundary', [boundary], regress)

        def update(day):
            frame = DB.load('models', 'tushare_cne5_exp', day).set_index('secid')
            keys = ['leverage', 'earnings_yield', 'growth']
            if regressions and any(int(d) in regressions for d in CALENDAR.trailing(day, 253, 'td')[:-1]):
                keys.append('residual_volatility')
            for key in keys:
                guard(item=f'{day}/{key}')
                series = getattr(model, f'calc_{key}')(day).fillna(0)
                if not frame.index.isin(series.index).all():
                    raise ValueError(f'CNE5 {key} universe mismatch at {day}')
                current = series.reindex(frame.index)
                if not np.array_equal(frame[key], current, equal_nan=True):
                    frame[key] = current
                    changed.add(day)
            if day in changed:
                ledger.mark('exposure_writes', str(day))
                _publish(ledger, frame, 'models', 'tushare_cne5_exp', day)
            if day in changed or day in prior:
                following = CALENDAR.td(day, 1).as_int()
                if following in stored and (day in changed or following not in scope['inherited']):
                    regress(following)
            DATAVENDOR.data_storage_control()

        _repair_dates(ledger, guard, 'chronology', scope['exposures'], update)
        ledger.mark('scope', 'regression', sorted(regressions))
        ledger.mark('scope', 'style', sorted(changed | prior.intersection(scope['exposures'])))

    run_stage('exposure', replay)
    regressions = exposure.read('scope', 'regression')
    if regressions is None:
        # A completed containing interval can satisfy the stage without invoking
        # replay. Keep regression history for lookbacks, but only write in-range.
        for revision in exposure.prior_revisions:
            previous = Repair(exposure.db, guard, exposure.reserve, revision=revision, scoped=True)
            if previous.read('complete', 'exposure'):
                regressions = previous.read('scope', 'regression')
                if not isinstance(regressions, list):
                    raise ValueError(f'Invalid inherited CNE5 regression scope {revision}')
                style = previous.read('scope', 'style')
                if style is None:
                    style = list(map(int, previous.receipts('exposure_writes')))
                exposure.mark('scope', 'style', [d for d in style if first <= d <= (last or 99991231)])
                exposure.mark('scope', 'regression', regressions)
                break
        else:
            raise RuntimeError('Missing completed exposure scope for financial replay')

    if not isinstance(regressions, list):
        raise ValueError('Invalid CNE5 regression scope')
    style_dates = exposure.read('scope', 'style')
    if style_dates is None:
        style_dates = [int(d) for d in exposure.receipts('exposure_writes') if first <= int(d) <= (last or 99991231)]

    def risk(ledger):
        targets = ledger.read('scope', 'risk')
        if targets is None:
            affected = set(regressions)
            targets = [day for day in inventory(('cov', 'spec'), max(first, regressions[0]))
                       if affected.intersection(map(int, CALENDAR.trailing(day, 504, 'td')))] if regressions else []
            ledger.mark('scope', 'risk', targets)

        def publish(day):
            _publish(ledger, model.calc_common_risk(day), 'models', 'tushare_cne5_cov', day)
            _publish(ledger, model.calc_specific_risk(day), 'models', 'tushare_cne5_spec', day)

        _repair_dates(ledger, guard, 'risk', targets, publish)

    run_stage('risk', risk)
    return set(style_dates)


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
        first, last = bounds(guard, 0, 99991231)
        for days, lag in ClassicLabelsUpdater.LABEL_TYPES:
            if days >= 5:
                key = f'ret{days}' + ('_lag' if lag else '')
                guard(item=f'inventory/{key}')
                selected = [day for day in _label_dates(regressions, days, lag, key) if first <= day <= last]
                plan[key] = [days, lag, selected]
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
    reviewed_disclosures = revision == _REVIEWED_DISCLOSURES

    def ledger_for(name):
        version = namespace(guard, name, revision)
        prior = receipt_revisions(guard, revision, contract=name)
        return Repair(db, guard, reserve, revision=version, scoped=True, prior_revisions=prior)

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
        manifest = (_freeze(guard, False, reviewed_disclosures=True) if reviewed_disclosures else _freeze(guard, recovery))
        plan.mark('scope', 'manifest', manifest)
    factors = {name: FactorCalculator.get(name) for name in manifest['values']}
    by_category: dict[str, set[int]] = {}
    if not recovery:
        by_category['style'] = _risk_stages(guard, run_stage, ledger_for, inherit_legacy=not reviewed_disclosures)
        DATAVENDOR.RISK.clear_all()
        regressions = ledger_for('exposure').read('scope', 'regression')
        if not run_stage('labels', lambda ledger: _labels(ledger, guard, regressions)):
            return 'waiting on data', 'incomplete residual return window'
        first, last = bounds(guard, 0, 99991231)
        for item in ledger_for('labels').receipts('label_writes'):
            key, day = item.split('/')
            if first <= int(day) <= last:
                by_category.setdefault('y' if key.endswith('_lag') else 'y_lag0', set()).add(int(day))
    changed = {}
    for phase, names in manifest['groups'].items():
        if not run_stage(phase, lambda ledger: _compare(ledger, guard, names, manifest['values'], factors)):
            return 'waiting on data', f'{phase} missing stored input'
        writes = ledger_for(phase).receipts('writes')
        for name in names:
            changed[name] = [day for day in manifest['values'][name] if f'{name}/{day}' in writes]
    pending_stats = manifest.get('pending_stats', {})

    def statistics(ledger):
        selected = {name: days for name, days in changed.items() if days}
        for name in pending_stats:
            selected.setdefault(name, [])
        _stats(ledger, [FactorCalculator.get(n) for n in selected], selected, pending=pending_stats)

    run_stage('statistics', statistics)
    for name, days in changed.items():
        by_category.setdefault(factors[name].category1, set()).update(days)

    def blocks(ledger):
        targets = ledger.read('scope', 'blocks')
        if targets is None:
            targets = {}
            for frame in _FRAMES:
                carried = manifest.get('pending_blocks', {})
                categories = set(by_category) | {name.split('/')[1] for name in carried}
                for key in sorted(categories):
                    selected = by_category.get(key, set()).union(carried.get(f'{frame}/{key}', []))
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


def replay_reviewed_disclosures(guard, _slot: float) -> tuple[str, str]:
    """Refresh CNE5 and dependent outputs after the December 14 disclosure review."""
    return _run(guard, _REVIEWED_DISCLOSURES)
