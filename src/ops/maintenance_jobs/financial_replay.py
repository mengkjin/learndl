"""Reconcile existing financial outputs after source recovery, persisting only changed dates."""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from hashlib import sha256
from itertools import chain, groupby
import json
import os
from pathlib import Path
import sqlite3
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from src.ops.factor_replay import parallel_values, worker_limit
from src.ops.factor_replay_worker import Value
from src.ops.financial_replay_admission import REVIEWED_REPLAY
from src.ops.financial_replay_review import begin_review, compare_values
from src.ops.maintenance_stages import StageReports, bounds, namespace, progress, receipt_revisions, stage, stat_receipt_dates
from src.ops.nightly_factor_repair import Repair, _factor_groups, _fingerprint, _INTRADAY, _stats
from src.ops.nightly_maintenance import disk_reserve_gib
from src.ops.scheduling.data_maintenance import Checkpoint, show_progress
from src.data.loader import DATAVENDOR, INDI, financial_observation_cache
from src.data.loader.financial_data import financial_conflict_context, financial_replay_legacy_inputs, frozen_financial_replay
from src.data.loader.financial_earnings import earnings_baseline, earnings_review
from src.data.loader.financial_review import review_disclosure
from src.data.loader.financial_versions import active_financial_versions
from src.ops.maintenance_stages import rebuild_data_block as rebuild_block
from src.res.derived.labels import ClassicLabelsUpdater
from src.data.util import DataBlock
from src.data.util.residual_labels import ResidualPolicy
from src.proj import CALENDAR, Const, DB, Logger, MACHINE, PATH
from src.res.factor.calculator import FactorCalculator
from src.res.factor.calculator.factor_calc import existing_factor_inputs
from src.res.factor.defs.stock.level1.behavior import momentum_umr_new
from src.res.risk.cne5 import TuShareCNE5_Calculator
from . import financial_consensus, financial_returns
from .financial_archive import issuer_additions, replay_conflict_archive
from .financial_journal import REPLAY_REVISION as _FULL_REVISION
from .financial_conflicts import audit_conflicts, audit_focus, verify_focus
from .financial_delta import EARNINGS_FACTORS, HISTORY_CONTRACT, followup_windows, pending_rechecks, priority_plan, record_corrections
from .financial_handoff import HandoffScope, ReplayHandoff, publication_order
from .financial_indicators import ReplayUniverseError, _repair
from .financial_pit import _model_dates, _publish, _repair_dates

if TYPE_CHECKING:
    from .adjfactor_handoff import AdjfactorStep

__all__ = ['retired', 'run_full', 'run', 'run_history', 'run_reviewed', 'formula_carry_identity']

_REVISION = 'financial_replay_v1'
_HISTORY_REVISION = 'financial_history_replay_v1'
_HISTORY_CONTRACT = HISTORY_CONTRACT
_INCOME_REVIEW_START = {
    'lpnp': 20180428,
    'ratio_cash': 20220429,
    **dict.fromkeys(('roic_qtr', 'roic_ttm', 'roic_zscore'), 20220421),
    'npro_core_ratio': 20180930,
    'ebit_tangible_ttm': 20180930,
    **{f'{measure}ev_ttm{suffix}': 20180930 for measure in ('ebit', 'ebitda')
       for suffix in ('', '_rank1y', '_rank3y')},
    # Earliest corrected filing per input family. Gross profit first changes
    # at the original report boundary, even when two later versions agree.
    **dict.fromkeys((
        'dedt_acce', 'dedt_accv', 'dedt_equ_ttm', 'dedt_equ_ttm_yoy', 'dedt_equ_yoy',
        'dedt_qoq', 'dedt_rank_delta', 'dedt_sales_ttm', 'dedt_ta_ttm', 'dedt_ttm_yoy',
        'dedt_yoy', 'dedt_yoy_zscore', 'etop_dedt_ttm', 'etop_dedt_ttm_rank1y', 'etop_dedt_ttm_rank3y',
    ), 20221208),
    **dict.fromkeys(('cfo_cf_qtr', 'expense_sales_qtr', 'expense_sales_ttm', 'expense_sales_zscore'), 20230428),
    'ratio_quick': 20240423,
    **dict.fromkeys((
        'assetcur_asset', 'liab_equ', 'liab_ta', 'ratio_current', 'ta_equ',
        'eps_acce', 'eps_accv', 'eps_rank_delta', 'eps_yoy_zscore',
        'gp_acce', 'gp_accv', 'gp_margin_acce', 'gp_margin_accv', 'gp_margin_qtr',
        'gp_margin_rank_delta', 'gp_margin_ttm', 'gp_margin_ttm_yoy', 'gp_margin_yoy',
        'gp_margin_yoy_zscore', 'gp_margin_zscore', 'gp_qoq', 'gp_rank_delta',
        'gp_ta_qoq_trend', 'gp_ta_qtr', 'gp_ta_ttm', 'gp_ta_yoy_trend', 'gp_ta_zscore',
        'gp_ttm_yoy', 'gp_yoy', 'gp_yoy_zscore', 'sue_gp', 'sue_gp_reg',
    ), 20240427),
}
_REVIEWED_START = {
    'liab_equ': 20220315, 'liab_ta': 20220315,
    'ta_equ': 0, 'ratio_cash': 0, 'ratio_current': 0, 'ratio_quick': 0,
    'npro_core_ratio': 20220315,
    'cfo_cf_qtr': 20230428,
    **dict.fromkeys((
        'tax_acce', 'tax_accv', 'tax_equ_qtr', 'tax_equ_ttm', 'tax_equ_zscore',
        'tax_qoq', 'tax_yoy', 'tax_ttm_yoy', 'tax_rank_delta', 'tax_yoy_zscore', 'sue_tax', 'sue_tax_reg',
    ), 20220706),
    'btop_augment': 20250311, 'etop_augment': 20250429, 'valuation_augment': 20250311,
}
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
    direct = ({name for name in base if not name.startswith('fcfetop_')} - set(_INTRADAY)) | set(_ANNOUNCEMENTS) | {'liab_equ', 'cfev_stability'}
    return {'values': sorted(direct - set(_RESIDUALS) - {'dtop_stability'}), 'residuals': _RESIDUALS,
            'components': list(first), 'composite': list(second)}


def _full_groups() -> dict[str, list[str]]:
    """The six FCFE factors share one pass with the rest of the independent calculators."""
    groups = _groups(False)
    # DTOP only uses trading data. Event-adjusted UMR reads financial/disclosure.
    base = set(groups['values']) | set(_groups(True)['values'])
    # The four event-adjusted UMRs neutralize against CNE5 industry and size.
    groups['residuals'] = [*_RESIDUALS, *momentum_umr_new.__all__]
    groups['values'] = sorted(base - {'dtop_rank3y'})
    names = list(chain.from_iterable(groups.values()))
    if len(names) != len(set(names)) or not set(_INCOME_REVIEW_START).issubset(names):
        raise RuntimeError('Duplicate or missing financial dependency in full factor replay')
    return groups


def _inventory_groups(*, reviewed: bool, adjusted: bool) -> dict[str, list[str]]:
    """Assign a single owner to each factor before freezing the factor-date inventory."""
    groups = _full_groups()
    if reviewed:
        groups['values'] = sorted([*groups['values'], *financial_returns.MARKET_FACTORS])
        groups['residuals'].extend(financial_returns.EVENT_FACTORS)
    if adjusted:
        from . import financial_bse_dependents
        from .financial_adjustments import PRICE_FACTORS

        if not reviewed:
            raise ValueError('Adjusted factor inventory requires isolation')
        groups['values'] = sorted(set(groups['values']).union(financial_consensus.FORECASTS).difference(PRICE_FACTORS))
        groups['components'] = sorted(set(groups['components']).union(PRICE_FACTORS))
        financial_bse_dependents.expand_groups(groups)
        owners: dict[str, str] = {}
        for phase, names in groups.items():
            for name in names:
                if name in owners:
                    raise ValueError(f'Duplicate adjusted factor {name} in {owners[name]} and {phase}')
                owners[name] = phase
    return groups


def _matches_adjusted_inventory(plan: dict) -> bool:
    """Reject a stale or duplicate work list on resume and again before acceptance."""
    groups = _inventory_groups(reviewed=True, adjusted=True)
    values = plan['values']
    return (plan['groups'] == groups and set(values) == set(chain.from_iterable(groups.values()))
            and all(days == sorted(set(days)) for days in values.values()))


def _full_inventory(ledger: Repair, *, adjusted: bool = False) -> None:
    """Freeze existing history and fill only interior calendar gaps with live trading inputs."""
    through = ledger.read('scope', 'cutoff')
    if through is None:
        through = int(CALENDAR.updated())
        ledger.mark('scope', 'cutoff', {'day': through})
    else:
        through = int(through['day'])
    trades = set(map(int, DB.dates('trade', 'day_val').slice(end=through)))
    if not trades:
        raise RuntimeError('Financial replay requires a nonempty trading calendar')
    from src.ops.financial_version_replay import _IsolatedCheckpoint

    reviewed = isinstance(ledger.guard, _IsolatedCheckpoint)
    if adjusted:
        from . import financial_bse_dependents

    groups = _inventory_groups(reviewed=reviewed, adjusted=adjusted)
    inventory = financial_returns.statistics_inventory() if reviewed else {}
    values, gaps, absent = {}, {}, []
    for name in chain.from_iterable(groups.values()):
        ledger.guard(item=f'inventory/{name}')
        row = ledger.read('inventory', name)
        if row is None:
            factor = FactorCalculator.get(name)
            stored = set(map(int, factor.stored_dates(start=factor.init_date, end=through)))
            expected = set()
            if adjusted and name in financial_consensus.FORECASTS:
                scheduled = factor.update_calendar.slice(factor.init_date, through)
                historical = chain.from_iterable(inventory.get(name, {}).values())
                expected = set(financial_consensus.planned_dates(through, scheduled, stored, historical, trades))
                # A new security grid requires its own prior review. Never silently create it.
                if expected - stored:
                    raise ValueError(f'Unreviewed consensus partitions: {name} {sorted(expected - stored)[:5]}')
            elif stored and through <= factor.final_date:
                expected = set(map(int, factor.update_calendar.slice(min(stored), max(stored))))
            if adjusted:
                stored, expected = financial_bse_dependents.limit_dates(name, stored, expected)
            missing = expected - stored
            row = {'dates': sorted(stored | (missing & trades)), 'gaps': sorted(missing),
                   'missing_trade': sorted(missing - trades)}
            ledger.mark('inventory', name, row)
        if row['gaps']:
            gaps[name] = row['gaps']
        if not row['dates']:
            absent.append(name)
        values[name] = row['dates']
    if not any(values.values()):
        raise RuntimeError('No published financial factor history')
    # The formula job still owns intraday and DTOP values. Its downstream
    # stages were retired, so collect those obligations from the producer,
    # without consulting either old financial replay. FCFE is replayed in full.
    stats, blocks = _formula_pending(ledger.guard, False, phase='inventory')
    extra = {}
    if reviewed:
        ledger.guard.verify_formula_carry(formula_carry_identity(through, stats, blocks))
        for name in inventory:
            FactorCalculator.get(name)
        extra['return_stats'] = inventory
    ledger.mark('scope', 'manifest', {**extra, 'through': through, 'groups': groups, 'values': values,
                                      'pending_stats': stats, 'pending_blocks': blocks,
                                      'gaps': gaps, 'unpublished': absent})
    detail = (f'Full financial inventory through {through}: {len(values)} factors, '
              f'{sum(map(len, values.values()))} factor dates, {sum(map(len, gaps.values()))} interior gaps, '
              f'{len(stats)} carried formula statistics and {len(blocks)} block classes, no history: {absent}. '
              'See inventory receipts for dates and unavailable trading inputs.')
    Logger.info(detail, vb_level=0)
    progress(ledger.guard, len(values), detail)


def _formula_pending(guard, recovery, *, phase='values', source: Path | None = None):
    """Carry outstanding v2 work, using the extension's own inventory when available."""
    first, last = bounds(guard, 0, 99991231)
    from src.ops.financial_version_replay import _IsolatedCheckpoint

    path = source or (guard.formula_ledger if isinstance(guard, _IsolatedCheckpoint)
                      else PATH.local / MACHINE.name / 'stock_factor_formulas_v1' / 'progress-v2.sqlite')
    stats, blocks = {}, {}
    if not path.is_file():
        if source is not None or isinstance(guard, _IsolatedCheckpoint):
            raise RuntimeError('Reviewed replay is missing the frozen formula ledger')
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
            selected = {day for day in dates if first <= day <= last and name.startswith('fcfetop_') == recovery}
            if not selected:
                continue
            guard(stage=phase, item=f'carry/{name}')
            factor = FactorCalculator.get(name)
            if recovery:
                selected = {day for day in selected if day >= factor.init_date}
            if not finished:
                # Date inventory is valid even when historical returns may no longer be read.
                stored_dates = (financial_returns.statistics_dates(factor.db_key)
                                if source is not None or isinstance(guard, _IsolatedCheckpoint)
                                else factor.stats_stored_dates())
                for period, stored in stored_dates.items():
                    done = (stat_receipt_dates(db, [('stats', 'stats-plan', name)], name, period)
                            if extension is None else set())
                    missing = sorted(selected.intersection(map(int, stored)) - done)
                    if missing:
                        stats.setdefault(name, {})[period] = missing
            for frame, key in pending_blocks:
                if factor.category1 == key:
                    blocks.setdefault(f'{frame}/{key}', set()).update(selected)
    return stats, {key: sorted(days) for key, days in blocks.items()}


def formula_carry_identity(through: int, stats=None, blocks=None, *, source: Path | None = None) -> dict:
    """Bind the carried scope to the stored statistics and the readable fit/predict dates."""
    if stats is None or blocks is None:
        stats, blocks = _formula_pending(lambda **_: None, False, source=source)
    available = {}
    for item, days in blocks.items():
        frame, key = item.split('/')
        if frame not in _FRAMES:
            raise ValueError(item)
        path = DataBlock.path_preprocess(key, frame)
        available[item] = sorted(set(days).intersection(
            int(day) for day in DataBlock.preprocess_dates(key, frame) if day <= through)) if path.is_dir() else []
    plan = {'through': through, 'statistics': stats, 'blocks': available}
    return {'statistics_factors': len(stats), 'block_classes': len(blocks),
            'block_dates': sum(map(len, available.values())),
            'sha256': sha256(json.dumps(plan, sort_keys=True, separators=(',', ':')).encode()).hexdigest()}


def _freeze(guard, recovery, *, inherit_legacy=True):
    # Strict cumulative inputs can change any historical window, even before
    # the first capped period. Compare existing values rather than rewriting ranges.
    groups = _groups(recovery)
    values = {}
    first, last = bounds(guard, None, None)
    traded = DB.dates('trade', 'day_val').slice(first, last) if recovery and inherit_legacy else None
    for name in chain.from_iterable(groups.values()):
        guard(stage='values', item=f'inventory/{name}')
        factor = FactorCalculator.get(name)
        start = max(first or 0, factor.init_date)
        if last and start > last:
            values[name] = []
            continue
        stored = factor.stored_dates(start=start, end=last)
        if traded is not None:
            stored = stored.union(factor.update_calendar.slice(start, last).intersect(traded))
        values[name] = list(map(int, stored))
    stats, blocks = _formula_pending(guard, recovery) if inherit_legacy else ({}, {})
    return {'groups': groups, 'values': values, 'pending_stats': stats, 'pending_blocks': blocks}


def _universe_inputs(factor, day):
    """Retry a parked date only when a relevant file or operator token changes."""
    paths = (factor.target_path(day), DB.path('information', 'description'),
             PATH.resource / 'default_data' / 'mapping' / 'code' / 'secid.json',
             Path(__file__), Path(__file__).with_name('financial_indicators.py'),
             PATH.srcs / 'res' / 'factor' / 'calculator' / 'factor_calc.py')
    return [*map(_fingerprint, paths), os.environ.get('LEARNDL_FINANCIAL_RETRY', '')]


def _compare(ledger, guard, names, values, factors, *, allow_create: bool | set[str] = False, covered=(),
             targets=None, pending=None, recheck=(), parallel=True, focus=(), verified_stage='universe_verified',
             followup=()):
    # Only known pre-publication universe errors can be isolated. In particular,
    # a writer error, a pause or a programming error must unwind immediately.
    pending = set() if pending is None else pending
    errors = ledger.receipts('universe_errors')
    blocked = set()
    priority = set(focus)
    items = sorted((day, n) for n in names for day in values[n])
    done = set(ledger.receipts('values')).union(covered).difference(recheck, followup)
    count = sum(f'{n}/{day}' in done for day, n in items)
    show_progress(guard, 'factor_values', count, len(items), 'factor_dates')

    def ready(day, name):
        item = f'{name}/{day}'
        prior = errors.get(item)
        if (item in pending
                or (prior and prior['attempts'] >= 2 and prior['inputs'] == _universe_inputs(factors[name], day))
                or any(f'{source}/{day}' in blocked or f'{source}/{day}' in pending
                       or factors[source].load_factor(day).empty for source in _INPUTS.get(name, ()))):
            blocked.add(item)
            return False
        return True

    def compare_value(day, name, result=None):
        nonlocal count
        item = f'{name}/{day}'
        prior = errors.get(item)
        try:
            selected = targets.get(item) if targets else None
            options = {'calculated': result} if result is not None else {}
            create = item in allow_create if isinstance(allow_create, set) else allow_create
            _repair(ledger, factors[name], day, selected, allow_create=create, reconcile_listings=True, **options)
        except ReplayUniverseError as exc:
            inputs = _universe_inputs(factors[name], day)
            repeated = prior and prior['inputs'] == inputs and prior['error'] == str(exc)
            attempts = prior['attempts'] + 1 if repeated else 1
            ledger.mark('universe_errors', item, dict(inputs=inputs, error=str(exc), attempts=attempts))
            Logger.warning(f'Financial replay pending | {exc} | attempt={attempts}')
            blocked.add(item)
            return False
        if item in recheck:
            ledger.mark(verified_stage, item)
        if item in followup:
            ledger.mark(_FOLLOWUP_SCOPE, item)
        count += 1
        show_progress(guard, 'factor_values', count, len(items), 'factor_dates', last_completed=item)
        progress(guard, count, f'{count}/{len(items)} factor dates compared')
        return True

    def publish(result: Value) -> bool:
        if result.frame is None:
            raise RuntimeError(f'Missing calculation for {result.name}/{result.day}')
        return compare_value(result.day, result.name, result.frame)

    urgent: dict[int, list[str]] = defaultdict(list)
    waiting: dict[int, list[str]] = defaultdict(list)
    for day, name in items:
        item = f'{name}/{day}'
        if item not in done:
            (urgent if item in priority else waiting)[day].append(name)
    workers = 1
    if not urgent and parallel and isinstance(guard, Checkpoint):
        phase = guard.position.get('stage')
        # In v2 the entire CNE5 and label history is sealed before residuals.
        residuals_ready = (phase == 'residuals' and guard.stage_reports is not None
                           and guard.stage_reports.job.revision == _FULL_REVISION)
        residuals_ready |= phase == 'residuals' and active_financial_versions() is not None
        if phase in ('fcfe_values', 'values', 'components', 'composite') or residuals_ready:
            workers = worker_limit(guard, 'financial', len(waiting))
    if workers > 1 and isinstance(guard, Checkpoint):
        parallel_values(guard, 'financial', waiting, workers, publish, ready=ready)
    else:
        with financial_observation_cache():
            for day, day_names in chain(urgent.items(), waiting.items()):
                DATAVENDOR.data_storage_control()
                for name in day_names:
                    if f'{name}/{day}' in pending:
                        blocked.add(f'{name}/{day}')
                        continue
                    guard(item=f'{name}/{day}')
                    if ready(day, name):
                        compare_value(day, name)
    writes = ledger.receipts('writes')
    totals = {key: sum(row.get(key, 0) for row in writes.values() if isinstance(row, dict))
              for key in ('missing', 'filled', 'revised')}
    detail = (f'{count} factor dates compared, {len(writes)} changed. Stock values newly missing '
              f'{totals["missing"]}, filled {totals["filled"]}, revised {totals["revised"]}')
    if blocked:
        pending.update(blocked)
        detail += f'. Pending {len(blocked)}, sample={sorted(blocked)[:5]}'
    Logger.info(detail, vb_level=0)
    progress(guard, count, detail)
    return not blocked


def _latest_receipts(db: sqlite3.Connection, stage: str) -> dict[int, int]:
    """Compare publication order within the append/replace replay ledger across revisions."""
    return {int(item): position for item, position in publication_order(db, stage).items()
            if len(item) == 8 and item.isdecimal()}


def _prior_risk(ledger, *, inherit_legacy=True) -> tuple[list[int], list[int]]:
    """Recover the predecessor's publications and earlier replay scopes."""
    writes = _latest_receipts(ledger.db, 'exposure_writes')
    completed = _latest_receipts(ledger.db, 'regression_done')
    exposures = set(writes)
    regressions = set(completed)
    path = PATH.local / MACHINE.name / 'financial_pit_920985_v1' / 'progress.sqlite'
    if inherit_legacy and path.is_file():
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            published = set(_latest_receipts(db, 'exposure'))
            exposures.update(published)
            # The predecessor wrote dates in order, with no intent before the
            # replace. Only its first unreceipted date could already be on disk.
            row = db.execute("SELECT value FROM checkpoints WHERE stage='scope' AND item='manifest'").fetchone()
            if row:
                for day in json.loads(row[0]).get('exposures', []):
                    if day not in published:
                        exposures.add(day)
                        break
            regressions.update(_latest_receipts(db, 'regression'))
    # A checkpoint may stop after replacing exposure, before even recording regression intent.
    for day, position in writes.items():
        following = CALENDAR.td(day, 1).as_int()
        if completed.get(following, 0) < position:
            regressions.discard(following)
    for day, position in _latest_receipts(ledger.db, 'regression_writes').items():
        if completed.get(day, 0) < position:
            regressions.discard(day)
            exposures.add(CALENDAR.td(day, -1).as_int())
    return sorted(exposures), sorted(regressions)


def _estimation_digest(frame: pd.DataFrame) -> str:
    """Bind security order and every regression input, including the industry mask."""
    values = pd.util.hash_pandas_object(frame.astype(float), index=True)
    return sha256(json.dumps(list(frame.columns)).encode() + values.to_numpy().tobytes()).hexdigest()


def _record_exposure(ledger: Repair, day: int, frame: pd.DataFrame, previous: pd.DataFrame | None) -> None:
    """Audit the complete recomputation before its write intent. Preserve the original delta on retry."""
    industry = Const.Factor.RISK.indus
    if (frame.empty or not frame.index.is_unique or frame.index.hasnans
            or list(frame.columns) != ['estuniv', 'weight', *Const.Factor.RISK.common]
            or not frame.estuniv.isin([0, 1]).all() or not frame.market.eq(1).all()
            or not np.isfinite(frame.to_numpy()).all() or frame.weight.lt(0).any()
            or not frame[industry].isin([0, 1]).all().all() or frame[industry].sum(axis=1).gt(1).any()):
        raise ValueError(f'Invalid CNE5 estimation or exposure at {day}')
    if frame.estuniv[frame.index.isin(DATAVENDOR.INFO.get_data_exclusions(day)['secid'])].any():
        raise ValueError(f'Excluded CNE5 securities remain eligible at {day}')
    digest = _estimation_digest(frame)
    existing = ledger.read('st_estuniv', str(day))
    if existing is not None:
        if existing['digest'] != digest:
            raise ValueError(f'CNE5 estimation input changed during resume at {day}')
        return
    if previous is None:
        previous = frame  # The causal seed is computed in memory and never published.
    if (not previous.index.is_unique or previous.index.hasnans or not previous.columns.is_unique
            or set(previous.columns) != set(frame.columns)):
        raise ValueError(f'Invalid baseline CNE5 exposure at {day}')
    if len(previous.index.symmetric_difference(frame.index)):
        # Never silently align away a changed listing or symbol. Require explicit
        # roster approval even when numerical review can be deferred.
        from src.ops.financial_version_replay import check_factor_difference

        check_factor_difference('cne5_universe', day, previous.market, frame.market)
    shared = frame.index.intersection(previous.index)
    old = previous.loc[shared, frame.columns]
    new = frame.loc[shared]
    for name in frame.columns:
        if not old[name].eq(new[name]).all():
            compare_values(ledger.guard, f'cne5_{name}', day, old[name], new[name])
    before = previous.index[previous.estuniv.eq(1)]
    after = frame.index[frame.estuniv.eq(1)]
    ledger.mark('st_estuniv', str(day), dict(
        digest=digest, added=list(map(int, after.difference(before))), removed=list(map(int, before.difference(after))),
        introduced=list(map(int, frame.index.difference(previous.index))),
        dropped=list(map(int, previous.index.difference(frame.index))),
        weight_differences=int(old.weight.ne(new.weight).sum()),
        industry_changes=int(old[industry].ne(new[industry]).any(axis=1).sum()),
        unclassified=list(map(int, frame.index[frame[industry].sum(axis=1).eq(0)])),
    ))


def _verify_residual_returns(day: int, exposure: pd.DataFrame, coef: pd.DataFrame, resid: pd.DataFrame) -> None:
    """Read the effective day independently, bypassing the trade cache and validating mapped keys."""
    quotes = DB.load('trade', 'day', day, missing_ok=False)
    if (quotes.empty or quotes.secid.isna().any() or quotes.secid.duplicated().any()
            or not resid.index.equals(exposure.index) or not exposure.index.is_unique):
        raise ValueError(f'Invalid CNE5 return keys at {day}')
    observed = quotes.set_index('secid').reindex(exposure.index)
    actual = observed.pctchange.where(observed.volume.gt(0), 0.) / 100
    params = coef.set_index('factor_name').coef
    if not params.index.is_unique or set(params.index) != set(Const.Factor.RISK.common):
        raise ValueError(f'Incomplete CNE5 coefficients at {day}')
    implied = exposure[params.index].dot(params) + resid.resid
    bad = ~np.isfinite(implied) | ~np.isfinite(actual) | (implied - actual).abs().gt(1e-10)
    if bad.any():
        raise ValueError(f'CNE5 residual return mismatch at {day}: {list(actual.index[bad][:5])}')


def _risk_stages(guard, run_stage, ledger_for, *, inherit_legacy=True, exposure_only=False, verify_returns=False,
                 handoff: ReplayHandoff | None = None, full_through: int | None = None):
    """Replay exposures and next-session regressions in causal date order."""
    model = TuShareCNE5_Calculator()
    start, last = bounds(guard, model.START_DATE, None)
    full = full_through is not None
    reviewed = full and active_financial_versions() is not None
    if full:
        if handoff or inherit_legacy or exposure_only:
            raise RuntimeError('Full CNE5 rebuild cannot inherit legacy receipts')
        model.strict_history = True
        DATAVENDOR.clear_all()
        last = full_through
    first = max(start, model.START_DATE)
    exposure = ledger_for('exposure')

    def inventory(keys, since):
        if last is None:
            return _model_dates(keys, since)
        return _model_dates(keys, since, last)

    def replay(ledger):
        scope = ledger.read('scope', 'chronology')
        if scope is None:
            prior, inherited = ([], []) if full else _prior_risk(ledger, inherit_legacy=inherit_legacy)
            scope = {'exposures': inventory(('exp',), first),
                     'regressions': inventory(('coef', 'res'), first),
                     'prior': prior, 'inherited': inherited}
            if full_through is not None:
                if reviewed:
                    scope['full_cne5_v1'] = [first, full_through]
                # Both regression outputs may be absent together. Production
                # CNE5 requires every trading day from START_DATE, including
                # the first one (its prior exposure is bootstrapped by calc_model).
                expected = set(map(int, CALENDAR.range(first, full_through, 'td', until_today=False)))
                missing = sorted(expected.difference(scope['exposures']))
                if missing:
                    raise RuntimeError(f'Missing {len(missing)} CNE5 exposures, sample={missing[:5]}')
                if (set(scope['exposures']) | set(scope['regressions'])) - expected:
                    raise RuntimeError('Unexpected CNE5 date outside the frozen trading calendar')
                scope['regression_gaps'] = sorted(expected.difference(scope['regressions']))
                scope['regressions'] = sorted(expected.union(scope['regressions']))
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
            if reviewed:
                previous = CALENDAR.td(following, -1).as_int()
                if previous < first:
                    model.exposure.trim(previous)
                    seed = model.get_exposure(previous)
                    _record_exposure(ledger, previous, seed, None)
                expected = ledger.read('st_estuniv', str(previous))

                def audit(frame: pd.DataFrame, traded: pd.Series, sample: pd.Index) -> None:
                    if not expected or _estimation_digest(frame) != expected['digest']:
                        raise ValueError(f'Unverified CNE5 exposure {previous} for {following}')
                    if not model.regression_sample(frame, traded).equals(sample):
                        raise ValueError(f'Incorrect CNE5 regression sample at {following}')
                    active = frame.index[traded]
                    excluded = active.intersection(frame.index[frame.estuniv.eq(1)]).difference(sample)
                    ledger.mark('st_sample', str(following), dict(
                        exposure=previous, size=len(sample), rows=len(frame),
                        added=list(map(int, sample.intersection(expected['added']))),
                        skipped=list(map(int, excluded)),
                        removed=list(map(int, active.intersection(expected['removed']))),
                    ))

                coef, resid = model.calc_model(following, audit_sample=audit)
                if not resid.index.equals(model.get_exposure(previous).index):
                    raise ValueError(f'Incomplete CNE5 residual coverage at {following}')
                if verify_returns:
                    _verify_residual_returns(following, model.get_exposure(previous), coef, resid)
                    ledger.mark('residual_returns', str(following))
            else:
                coef, resid = model.calc_model(following)
            ledger.mark('regression_writes', str(following))
            _publish(ledger, coef, 'models', 'tushare_cne5_coef', following)
            _publish(ledger, resid, 'models', 'tushare_cne5_res', following)
            ledger.mark('regression_done', str(following))
            regressions.add(following)

        # An extension can start on the session immediately after a changed
        # exposure. Only its regression belongs to this new interval.
        if stored and not full:
            boundary = min(stored)
            previous = CALENDAR.td(boundary, -1).as_int()
            if previous < first and previous in prior and boundary not in scope['inherited']:
                _repair_dates(ledger, guard, 'boundary', [boundary], regress)

        def update(day):
            frame = DB.load('models', 'tushare_cne5_exp', day).set_index('secid')
            if full:
                guard(item=f'{day}/full_exposure')
                model.exposure.trim(day)
                rebuilt = model.get_exposure(day)
                if reviewed:
                    _record_exposure(ledger, day, rebuilt, frame)
                ledger.mark('exposure_writes', str(day))
                _publish(ledger, rebuilt, 'models', 'tushare_cne5_exp', day)
                # Require the next WLS to consume the persisted partition, including on resume.
                model.exposure.trim(day)
                DATAVENDOR.data_storage_control()
                return
            keys = ['leverage', 'earnings_yield', 'growth']
            if regressions and any(int(d) in regressions for d in CALENDAR.trailing(day, 253, 'td')[:-1]):
                keys.append('residual_volatility')
            for key in keys:
                guard(item=f'{day}/{key}')
                with financial_conflict_context(f'cne5_{key}', factor_day=day):
                    series = getattr(model, f'calc_{key}')(day).fillna(0)
                if active_financial_versions() is not None:
                    compare_values(ledger.guard, f'cne5_{key}', day, frame[key], series)
                    if len(series.index.symmetric_difference(frame.index)):
                        raise ValueError(f'CNE5 {key} needs a complete exposure rebuild at {day}')
                if not frame.index.isin(series.index).all():
                    raise ValueError(f'CNE5 {key} universe mismatch at {day}')
                current = series.reindex(frame.index)
                if not np.allclose(frame[key], current, rtol=1e-12, atol=1e-12, equal_nan=True):
                    frame[key] = current
                    changed.add(day)
            if day in changed:
                ledger.mark('exposure_writes', str(day))
                _publish(ledger, frame, 'models', 'tushare_cne5_exp', day)
            if day in changed or day in prior:
                following = CALENDAR.td(day, 1).as_int()
                written = ledger.read('regression_done', str(following))
                if following in stored and not written and (day in changed or following not in scope['inherited']):
                    regress(following)
            DATAVENDOR.data_storage_control()

        if full:
            exposures = set(scope['exposures'])
            if not stored or not exposures:
                raise RuntimeError('No stored CNE5 history for full replay')

            def full_day(day):
                # Today's return regression requires yesterday's exposure.
                # Today's residual-volatility exposure uses strictly earlier regressions.
                if day in stored and day not in regressions:
                    previous = CALENDAR.td(day, -1).as_int()
                    if previous >= first and previous not in exposures:
                        raise RuntimeError(f'Missing prior exposure {previous} for CNE5 regression {day}')
                    regress(day)
                if day in exposures:
                    update(day)

            _repair_dates(ledger, guard, 'chronology', sorted(stored | exposures), full_day)
            if regressions != stored:
                raise RuntimeError('Incomplete full CNE5 regression history')
        else:
            _repair_dates(ledger, guard, 'chronology', scope['exposures'], update)
        ledger.mark('scope', 'regression', sorted(regressions))
        ledger.mark('scope', 'new_regression', sorted(map(int, ledger.receipts('regression_done'))))
        ledger.mark('scope', 'style', scope['exposures'] if full else sorted(changed | prior.intersection(scope['exposures'])))

    if reviewed and full_through is not None:
        from src.data.util.stock_info import use_st_history

        baseline = exposure.read('scope', 'chronology')
        if baseline is not None and baseline.get('full_cne5_v1') != [first, full_through]:
            raise RuntimeError('Frozen CNE5 chronology predates the full CNE5 rebuild. Preserve the previous generation.')
        with use_st_history(full_through):
            run_stage('exposure', replay)
        scope = exposure.read('scope', 'chronology')
        if (not scope or scope.get('full_cne5_v1') != [first, full_through]
                or set(scope['exposures']) != set(map(int, exposure.receipts('exposure_writes')))
                or set(scope['regressions']) != set(map(int, exposure.receipts('st_sample')))
                or set(scope['exposures']).difference(map(int, exposure.receipts('st_estuniv')))):
            raise RuntimeError('Incomplete ST receipts for reviewed CNE5 replay')
    else:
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
        if exposure_only:
            exposure.mark('scope', 'style', style_dates)

    if exposure_only:
        return set(style_dates)

    def risk(ledger):
        targets = ledger.read('scope', 'risk')
        if targets is None and full:
            existing = set(inventory(('cov', 'spec'), first))
            expected = set(map(int, regressions))
            if not expected:
                raise RuntimeError('Missing full CNE5 regression history')
            if existing - expected:
                raise RuntimeError('Unexpected CNE5 risk date outside the frozen trading calendar')
            targets = sorted(expected)
            ledger.mark('scope', 'risk_gaps', sorted(expected - existing))
            ledger.mark('scope', 'risk', targets)
        if targets is None:
            completed = _latest_receipts(ledger.db, 'regression_done')
            published = _latest_receipts(ledger.db, 'risk')
            donor_regressions = handoff.exposure_scope()[0] if handoff else set()
            donor_completed = _latest_receipts(handoff.db, 'regression_done') if handoff else {}
            donor_published = _latest_receipts(handoff.db, 'risk') if handoff else {}
            current_regressions = set(regressions)
            affected = current_regressions | donor_regressions
            targets = []
            if affected:
                for day in inventory(('cov', 'spec'), max(first, min(affected))):
                    lookback = set(map(int, CALENDAR.trailing(day, 504, 'td')))
                    # Legacy regressions predate this ledger. A missing risk receipt still needs a replay.
                    current_due = any(completed.get(d, 0) > published.get(day, -1)
                                      for d in lookback.intersection(current_regressions))
                    prior_due = any(
                        donor_completed.get(d, 0) > donor_published.get(day, -1)
                        for d in lookback.intersection(donor_regressions)
                    )
                    if current_due or prior_due:
                        targets.append(day)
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
    dates = sorted(regressions)
    affected = {int(day) for offset in range(days + 1)
                for day in CALENDAR.offset(dates, -offset - int(lag), 'td')}
    return sorted(affected.intersection(map(int, DB.dates('labels', key))))


def _labels(ledger, guard, regressions, *, handoff: ReplayHandoff | None = None, reviewed: bool = False):
    """Update just the residual column using the production label's inclusive return window."""
    plan = ledger.read('scope', 'labels')
    if plan is None:
        plan = {}
        first, last = bounds(guard, 0, 99991231)
        donor_regressions = handoff.exposure_scope()[0] if handoff else set()
        for days, lag in ClassicLabelsUpdater.LABEL_TYPES:
            if days >= 5:
                key = f'ret{days}' + ('_lag' if lag else '')
                guard(item=f'inventory/{key}')
                targets = set(_label_dates(regressions, days, lag, key))
                if handoff:
                    targets.update(day for day in _label_dates(donor_regressions, days, lag, key)
                                   if not handoff.label_checked(f'{key}/{day}'))
                selected = sorted(day for day in targets if first <= day <= last)
                if reviewed and regressions:
                    lower = max(first, ClassicLabelsUpdater.START_DATE,
                                CALENDAR.td(min(regressions), -int(lag)).as_int())
                    upper = min(last, CALENDAR.td(max(regressions), -days-int(lag)).as_int())
                    required = set(map(int, CALENDAR.range(lower, upper, 'td'))) if lower <= upper else set()
                    if not required or required.difference(selected):
                        raise ValueError(f'Frozen residual label coverage is incomplete for {key}, '
                                         f'sample={sorted(required.difference(selected))[:5]}')
                    selected = sorted(required)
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
            if reviewed or not np.array_equal(frame[field], updated, equal_nan=True):
                ledger.mark('label_writes', item)
                frame[field] = updated
                _publish(ledger, frame, 'labels', key, day)
            ledger.mark('labels', item)
            count += 1
            show_progress(guard, 'labels', count, total, 'label_dates', last_completed=item)
            progress(guard, count, f'{count}/{total} residual labels verified')
    return True


def _adjusted_labels(ledger: Repair, regressions: list[int], through: int,
                     residual_policy: ResidualPolicy = ResidualPolicy.LEGACY) -> bool:
    """Regenerate raw endpoints and residuals together, including new mature partitions."""
    calendar = list(map(int, CALENDAR.range(ClassicLabelsUpdater.START_DATE, through, 'td')))
    if not calendar or calendar[-1] != through or set(calendar).difference(regressions):
        raise ValueError('Missing adjusted label regression dates')
    jobs = ClassicLabelsUpdater.label_jobs()
    plan = {key: [days, lag, calendar[:-(days + int(lag))]] for days, lag, _, key in jobs}
    previous = ledger.read('scope', 'labels')
    frozen = ledger.read('scope', 'residual_policy')
    if frozen is None and previous is None and not ledger.receipts('labels'):
        ledger.mark('scope', 'residual_policy', {'version': residual_policy.value})
    elif frozen != {'version': residual_policy.value}:
        raise ValueError('Missing or changed residual policy during resume')
    if previous is None:
        ledger.mark('scope', 'labels', plan)
    elif previous != plan:
        raise ValueError('Adjusted label maturity changed during resume')
    done = ledger.receipts('labels')
    total = sum(len(calendar) - days - int(lag) for days, lag, _, _ in jobs)
    count = len(done)
    for i, day in enumerate(calendar):
        for days, lag, price, key in jobs:
            item = f'{key}/{day}'
            end = i + days + int(lag)
            if end >= len(calendar) or item in done:
                continue
            ledger.guard(item=item)
            if price == 'close' and days >= 5 and residual_policy == ResidualPolicy.LEGACY:
                panel = DATAVENDOR.RISK.get_exret(calendar[i + int(lag)], calendar[end])
                if len(panel) != days + 1:
                    return False
            frame = ClassicLabelsUpdater.calculate(day, days, lag, price, residual_policy=residual_policy)
            if frame is None or frame.empty:
                return False
            if (frame.secid.isna().any() or DB.secid2secid(frame.secid).duplicated().any()
                    or np.isinf(frame.drop(columns='secid').to_numpy(float)).any()):
                raise ValueError(f'Invalid adjusted label at {item}')
            ledger.mark('label_writes', item)
            _publish(ledger, frame, 'labels', key, day)
            ledger.mark('labels', item)
            count += 1
            show_progress(ledger.guard, 'labels', count, total, 'label_dates', last_completed=item)
        if i % 20 == 0:
            DATAVENDOR.data_storage_control()
    return count == total


def _published_items(db: sqlite3.Connection, kind: Literal['writes', 'label_writes']) -> set[str]:
    """Carry publication intents across stage revisions, never their completion receipts."""
    return {item for item, in db.execute(
        'SELECT DISTINCT item FROM checkpoints WHERE stage=? OR stage GLOB ?', (kind, f'*/{kind}')
    )}


_EARNINGS_SCOPE = 'earnings_20261226'
_FOLLOWUP_SCOPE = 'filing_followup_20261226'
_FOLLOWUP_DISCLOSURES = 'filing_disclosures_20261226'


def _followup_inputs() -> tuple[str, dict[str, int]]:
    """Bind the seven additional profit keys and all dated versions of the issuer review."""
    if INDI.supplements is None:
        raise RuntimeError('Missing supplements for incremental financial review')
    inputs = INDI.supplements.replay_inputs()
    issuer = issuer_additions(inputs)
    review = earnings_review()
    extra = {k: day for k, day in review.effective.items() if k not in earnings_baseline().effective}
    if len(extra) != 7:
        raise RuntimeError('Incomplete incremental financial review')
    digest = sha256(json.dumps([review.digest, inputs], sort_keys=True).encode()).hexdigest()
    return digest, extra | issuer


def _followup_rechecks(book: Repair, values: dict[str, list[int]], digest: str, starts: dict[str, int]) -> set[str]:
    """Freeze the additional work once. Previously verified items may overlap the first plan."""
    plan = book.read('scope', _FOLLOWUP_SCOPE)
    if plan is None:
        completed = book.receipts('values')
        windows = followup_windows(starts, values)
        items = sorted(f'{name}/{day}' for name, ranges in windows.items() for day in values[name]
                       if f'{name}/{day}' in completed and any(lo <= day < hi for lo, hi in ranges))
        plan = {'digest': digest, 'items': items}
        book.mark('scope', _FOLLOWUP_SCOPE, plan)
    if plan['digest'] != digest:
        raise RuntimeError('Incremental financial inputs changed during replay')
    return set(plan['items']).difference(book.receipts(_FOLLOWUP_SCOPE))


def _earnings_rechecks(book: Repair, values: dict[str, list[int]]) -> set[str]:
    """Freeze only previously completed profit dates, before comparing any new ones."""
    review = earnings_baseline()
    plan = book.read('scope', _EARNINGS_SCOPE)
    if plan is None:
        completed = book.receipts('values')
        start = min(review.effective.values())
        items = sorted(f'{name}/{day}' for name in EARNINGS_FACTORS.intersection(values)
                       for day in values[name] if day >= start and f'{name}/{day}' in completed)
        plan = {'digest': review.digest, 'items': items}
        book.mark('scope', _EARNINGS_SCOPE, plan)
    if plan['digest'] != review.digest:
        raise RuntimeError('Reviewed earnings inputs changed during replay')
    return set(plan['items']).difference(book.receipts(_EARNINGS_SCOPE))


def _review_earnings(book: Repair) -> None:
    _review_boundaries(book, 'earnings_disclosures_20261226', earnings_baseline().effective)


def _review_boundaries(book: Repair, stage_name: str, starts: dict[str, int]) -> None:
    """Keep the original PIT baseline. Record the new listing boundary in a separate audit."""
    checked = book.receipts(stage_name)
    for key in sorted(starts, key=lambda k: k.split('/')[3]):
        if key in checked:
            continue
        book.guard(item=f'{stage_name}/{key}')
        table, field, stock, period, day = key.split('/')
        receipt = review_disclosure(table, field, int(stock), int(period), int(day))
        book.mark(stage_name, key, receipt)
        checked[key] = receipt
    unresolved = [key for key, start in starts.items()
                  if checked[key].get('pit', {}).get(str(start), {}).get('values', {}).get(key.split('/')[1]) is None]
    Logger.info(f'PIT {stage_name}: {len(starts)} checked, {len(unresolved)} missing at effective boundary, '
                f'sample={unresolved[:5]}. Pending downstream acceptance.', vb_level=0)


def _verify_risk_block(book: Repair, frame: Literal['fit', 'predict'], key: str, days: list[int]) -> None:
    """Compare the published mmap to masked source partitions in bounded monthly slices."""
    from src.data.containers.block_storage import raw_sources_only
    from src.data.preprocess.processors import PrePros
    from src.proj.db.io.mmap import ArrayMemoryMap

    item = f'{frame}/{key}'
    if book.read('verified_risk', item) == days:
        return
    processor = PrePros.get_processor(key, frame)
    path = DataBlock.path_preprocess(key, frame)
    idx = ArrayMemoryMap.load(path, values=False, index=True)['index']
    ids = idx['secid']
    values = ArrayMemoryMap(path).view()
    if (not np.array_equal(idx['date'], days) or not len(ids) or not np.all(np.diff(ids) > 0)
            or tuple(values.shape) != (len(ids), len(days), 1, len(idx['feature']))):
        raise ValueError(f'Invalid CNE5 coordinates for {item}')
    offset = 0
    with raw_sources_only():
        for month, dates in groupby(days, lambda d: d // 100):
            batch = list(dates)
            book.guard(item=f'check/{item}/{month}')
            source = processor.pre_process(batch[0], batch[-1])
            if (source.empty or not np.array_equal(source.date, batch)
                    or not np.array_equal(source.feature, idx['feature']) or not np.isin(source.secid, ids).all()
                    or not np.array_equal(values[:, offset:offset + len(batch)],
                                          source.align_secid(ids).values, equal_nan=True)):
                raise ValueError(f'CNE5 values or masks differ for {item}/{month}')
            offset += len(batch)
    book.mark('verified_risk', item, days)


def _adjusted_panel_plan(book: Repair, through: int) -> dict[str, list[int]]:
    """Give the admitted replay sole ownership of both stored and missing training dates."""
    from src.ops.financial_version_replay import _ADJUSTED_BASE, _frozen_admission
    from src.shared.file_ops import real_tree
    from src.shared.numeric.ht_master import COLUMNS
    from .financial_price_dependents import _isolated
    from .ht_scope import HT_START, HT_END

    guard = _isolated(book)
    if _frozen_admission(guard.admission)['through'] != through:
        raise ValueError('Adjusted Huatai cutoff differs from admission')
    sessions = set(map(int, CALENDAR.range(HT_START, through, until_today=False)))
    if HT_START not in sessions or min(through, HT_END) not in sessions or through not in sessions:
        raise ValueError('Incomplete Huatai training calendar')
    required = {day for day in sessions if day <= HT_END}
    targets = {}
    created = {}
    for key in COLUMNS:
        # Always inventory the original mount. The upper layer may already
        # contain dates created before a checkpoint or an interrupted month.
        folder = real_tree(_ADJUSTED_BASE / 'data' / DB.DBPath.Parent('exposure', key).relative_to(PATH.data))
        suffix = DB.DBPath.PathExact('exposure', key, through).suffix
        stored = set()
        for path in folder.glob(f'????/{key}.????????{suffix}'):
            day = int(path.stem.split('.')[-1])
            if not 20100101 <= day <= through:
                continue
            if day not in sessions or path.parent.name != str(day // 10000) or not real_tree(path).is_file():
                raise ValueError(f'Invalid frozen Huatai partition: {path}')
            stored.add(day)
        targets[key] = sorted(stored | required)
        created[key] = sorted(required - stored)
    for name, value in [('ht_created', created), ('ht_panels', targets)]:
        prior = book.read('scope', name)
        if prior is None:
            book.mark('scope', name, value)
        elif prior != value:
            raise ValueError(f'Changed frozen Huatai scope: {name}')
    return targets


def _resume_panel_writes(book: Repair, plan: dict[str, list[int]], done: set[str]) -> None:
    """Join the two journals if interrupted after installation but before the stage checkpoint."""
    from src.ops.financial_version_replay import _publication_contents, _upper_path

    guard = book.guard
    installed = set()
    for key, days in plan.items():
        folder = _upper_path(DB.DBPath.Parent('exposure', key))
        expected = {_upper_path(DB.DBPath.PathExact('exposure', key, d)): f'{key}/{d}' for d in days}
        rows = guard.admission.execute('SELECT path,receipt,pending FROM publications WHERE path GLOB ?',
                                       (folder + '/*',))
        for path, raw, pending in rows:
            if path not in expected or pending is not None or not raw:
                raise ValueError(f'Unexpected or pending Huatai publication: {path}')
            item = expected[path]
            if item not in done:
                guard(item=f'ht_panels/recover/{item}')
                contents = _publication_contents(guard.root / path)
                if not contents or contents != json.loads(raw):
                    raise ValueError(f'Changed Huatai publication: {item}')
                book.mark('ht_panels', item)
                done.add(item)
            installed.add(item)
    if done != installed:
        raise ValueError('Missing Huatai publication receipt')


def _risk_panels(book: Repair, through: int, *, adjusted: bool = False) -> None:
    """Neutralize Huatai panels after risk. Only the adjusted generation may fill holes."""
    from src.data.preprocess.ht_master.panels import calculate_panels
    from src.shared.numeric.ht_master import COLUMNS

    plan = _adjusted_panel_plan(book, through) if adjusted else book.read('scope', 'ht_panels')
    if plan is None:
        plan = {key: sorted(int(d) for d in DB.dates('exposure', key) if 20100101 <= d <= through)
                for key in COLUMNS}
        book.mark('scope', 'ht_panels', plan)
    targets = {f'{key}/{day}' for key, days in plan.items() for day in days}
    receipts = book.receipts('ht_panels')
    done = set(receipts)
    if not done <= targets or any(value is not True for value in receipts.values()):
        raise ValueError('Invalid Huatai panel receipts')
    if adjusted:
        _resume_panel_writes(book, plan, done)
    todo: dict[int, list[str]] = defaultdict(list)
    for item in sorted(targets - done):
        key, date = item.split('/')
        todo[int(date)].append(key)
    for month, days in groupby(sorted(todo), lambda d: d // 100):
        book.guard(item=f'ht_panels/{month}')
        for day, key, frame in calculate_panels({day: todo[day] for day in days}):
            item = f'{key}/{day}'
            book.guard(item=f'ht_panels/{item}')
            if item not in targets or item in done or day // 100 != month:
                raise ValueError(f'Unexpected CNE5 panel {item}')
            _publish(book, frame, 'exposure', key, day)
            book.mark('ht_panels', item)
            done.add(item)
    if done != targets:
        raise ValueError('Incomplete CNE5 panel coverage')


def _full_outputs(guard, run_stage, ledger_for, *, reviewed=False,
                  adjfactor: AdjfactorStep | None = None) -> tuple[str, str]:
    """One pass over all financial factor partitions and each dependent publication."""
    from .financial_conflicts import audit_baseline

    # The reviewed launcher validates its complete-row boundaries separately.
    # The old audit calls legacy per-field diagnostics and records v3 keys.
    if not reviewed and not run_stage('pit_review', audit_baseline):
        return 'waiting on data', 'financial disclosure baseline checks pending'
    if adjfactor is not None and not reviewed:
        raise ValueError('Adjusted replay requires the isolated launcher')
    if adjfactor is not None:
        from .financial_bse import prepare

        prepare(ledger_for, run_stage, adjfactor.plan_digest)
    run_stage('inventory', _full_inventory if adjfactor is None else lambda book: _full_inventory(book, adjusted=True))
    manifest = ledger_for('inventory').read('scope', 'manifest')
    if manifest is None:
        raise RuntimeError('Missing independent financial replay inventory')
    if adjfactor is not None and not _matches_adjusted_inventory(manifest):
        raise ValueError('Combined factor inventory differs from the reviewed plan')
    groups, values, through = manifest['groups'], manifest['values'], manifest['through']
    required_blocks = ('style', 'indus', 'y', 'y_lag0')
    if reviewed:
        for name in required_blocks:
            guard(item=f'datablock-baseline/fit/{name}')
            if (not DataBlock.path_preprocess(name, 'fit').exists()
                    or not any(int(day) <= through for day in DataBlock.preprocess_dates(name, 'fit'))):
                raise ValueError(f'Frozen training block coverage is missing fit/{name}')
        for days, lag in ClassicLabelsUpdater.LABEL_TYPES:
            key = f'ret{days}' + ('_lag' if lag else '')
            if days >= 5 and not any(int(day) <= through for day in DB.dates('labels', key)):
                raise ValueError(f'Frozen residual label coverage is missing {key}')
    factors = {name: FactorCalculator.get(name) for name in values}
    gaps = {f'{name}/{day}' for name, days in manifest['gaps'].items() for day in days}
    pending: set[str] = set()

    def compare(phase):
        names = groups[phase]

        def verify(book):
            recheck = set()
            followup = set()
            if not reviewed and phase == 'values' and EARNINGS_FACTORS.intersection(names):
                recheck = _earnings_rechecks(book, values)
                digest, starts = _followup_inputs()
                followup = _followup_rechecks(book, values, digest, starts)
                _review_earnings(book)
                _review_boundaries(book, _FOLLOWUP_DISCLOSURES, starts)
            with existing_factor_inputs():
                if reviewed and phase == 'residuals':
                    pools = financial_returns.EVENT_FACTORS
                    upstream = [n for n in names if n not in pools]
                    if not _compare(book, guard, upstream, values, factors, allow_create=gaps, pending=pending):
                        return False
                    for name in pools:
                        financial_returns.rebuild_weights(book, factors[name], values[name])
                    return _compare(book, guard, pools, values, factors, allow_create=gaps, pending=pending)
                return _compare(book, guard, names, values, factors, allow_create=gaps, pending=pending,
                                recheck=recheck, verified_stage=_EARNINGS_SCOPE, followup=followup)

        return run_stage(phase, verify)

    for phase in ('values', 'components', 'composite'):
        if not compare(phase):
            return 'waiting on data', f'{phase}: {len(pending)} pending factor dates, sample={sorted(pending)[:5]}'
        if reviewed and phase == 'values' and adjfactor is not None:
            from .adjfactor_handoff import after_values

            if not after_values(adjfactor, through, ledger_for, run_stage):
                return 'waiting on data', 'Incomplete adjfactor handoff'
            from src.ops.financial_version_replay import _IsolatedCheckpoint

            if isinstance(guard, _IsolatedCheckpoint):
                guard.check_after_prices()
            DATAVENDOR.clear_all()
        if not reviewed and phase == 'values' and EARNINGS_FACTORS.intersection(groups[phase]):
            book = ledger_for(phase)
            plan = book.read('scope', _EARNINGS_SCOPE)
            review = earnings_baseline()
            digest, starts = _followup_inputs()
            followup = book.read('scope', _FOLLOWUP_SCOPE)
            if (not followup or followup['digest'] != digest
                    or set(followup['items']).difference(book.receipts(_FOLLOWUP_SCOPE))
                    or starts.keys() - book.receipts(_FOLLOWUP_DISCLOSURES).keys()):
                raise RuntimeError('Sealed factor receipts predate the incremental financial review')
            if (not plan or plan['digest'] != review.digest
                    or set(plan['items']).difference(book.receipts(_EARNINGS_SCOPE))
                    or review.effective.keys() - book.receipts('earnings_disclosures_20261226').keys()):
                raise RuntimeError('Sealed factor receipts predate the earnings review. Check the replay scope.')
    if adjfactor is not None:
        from src.ops.financial_version_replay import _IsolatedCheckpoint

        if isinstance(guard, _IsolatedCheckpoint):
            guard.check_before_risk()
        _risk_stages(guard, run_stage, ledger_for, inherit_legacy=False, full_through=through, verify_returns=True)
    else:
        _risk_stages(guard, run_stage, ledger_for, inherit_legacy=False, full_through=through)
    DATAVENDOR.RISK.clear_all()
    regressions = ledger_for('exposure').read('scope', 'regression')
    if not regressions:
        raise RuntimeError('Full financial replay lacks a regression scope')
    if adjfactor is not None:
        if ledger_for('exposure').receipts('residual_returns') != dict.fromkeys(map(str, regressions), True):
            raise RuntimeError('Incomplete adjusted CNE5 return checks')
        policy = adjfactor.residual_policy
        if not run_stage('labels', lambda ledger: _adjusted_labels(ledger, regressions, through, policy)):
            return 'waiting on data', 'incomplete adjusted return window'
        DATAVENDOR.clear_all()
    elif not run_stage('labels', lambda ledger: _labels(ledger, guard, regressions, reviewed=reviewed)):
        return 'waiting on data', 'incomplete residual return window'
    if not compare('residuals'):
        return 'waiting on data', f'Residual factors pending: {sorted(pending)[:5]}'

    def statistics(book):
        # The original replay could have published a factor without publishing
        # its statistics. Recompute all mature daily and weekly observations.
        limits = book.read('scope', 'maturity')
        if limits is None:
            # Statistics published while values were being compared may have
            # consumed the old values. Freeze maturity only at this stage.
            latest = CALENDAR.updated()
            limits = {period: min(through, int(CALENDAR.td(latest, -lag)))
                      for period, lag in (('daily', 1), ('weekly', 5))}
            book.mark('scope', 'maturity', limits)
        carry = manifest.get('pending_stats', {})
        targets = {}
        history = manifest['return_stats'] if reviewed else {}
        for name in sorted(values.keys() | carry.keys() | history.keys()):
            scheduled = set(values.get(name, ()))
            targets[name] = {period: sorted(day for day in scheduled.union(carry.get(name, {}).get(period, ()))
                                            if day <= end) for period, end in limits.items()}
            for period, days in history.get(name, {}).items():
                if days and days[-1] > limits[period]:
                    raise ValueError(f'Immature statistics in frozen history: {name}/{period}')
                targets[name][period] = sorted(set(targets[name][period]).union(days))
        if reviewed:
            financial_returns.rebuild_statistics(book, targets)
            return
        calculators = [factors[name] if name in factors else FactorCalculator.get(name) for name in targets]
        _stats(book, calculators, dict.fromkeys(targets, []), pending=targets)

    run_stage('statistics', statistics)

    def blocks(book):
        if reviewed:
            _risk_panels(book, through, adjusted=adjfactor is not None)
        targets = book.read('scope', 'blocks')
        if targets is None:
            # The dependent factorseq_stock_blocks job owns factorseq and
            # factorperf, so neither block is published twice.
            categories = {factor.category1 for name, factor in factors.items() if values[name]}
            categories.update(required_blocks)
            categories.update(('y_open', 'y_vwap'))
            if adjfactor is not None:
                from .financial_adjustments import PRICE_BLOCKS

                categories.update(PRICE_BLOCKS)
            targets = {}
            carry = manifest.get('pending_blocks', {})
            required = {f'{frame}/{key}' for frame in _FRAMES for key in categories}
            for item in sorted(required.union(carry)):
                frame, key = item.split('/')
                if frame not in _FRAMES:
                    raise ValueError(item)
                guard(item=f'inventory/{item}')
                with DataBlock.preprocess_lock(key, frame):
                    if DataBlock.path_preprocess(key, frame).exists():
                        live = {int(d) for d in DataBlock.preprocess_dates(key, frame) if d <= through}
                        dates = live if item in required else live.intersection(carry[item])
                        if dates:
                            targets[item] = sorted(dates)
            if reviewed:
                from src.data.preprocess.processors import PrePros

                for frame in _FRAMES:
                    for key in ('style', 'indus'):
                        start = PrePros.get_processor(key, frame).load_start
                        targets[f'{frame}/{key}'] = list(map(int, CALENDAR.range(start, through, 'td')))
            book.mark('scope', 'blocks', targets)
        if reviewed and any(not targets.get(f'{frame}/{key}') for frame in _FRAMES for key in required_blocks):
            raise ValueError('Reviewed replay has incomplete fit/predict style, indus or label scope')
        for item, dates in targets.items():
            frame, key = item.split('/')
            if frame not in _FRAMES:
                raise ValueError(item)
            if reviewed and key in ('style', 'indus'):
                if not rebuild_block(book, book.revision, frame, key):
                    return False
                _verify_risk_block(book, frame, key, dates)
                continue
            if not rebuild_block(book, book.revision, frame, key, repair_dates=set(dates)):
                return False
        if adjfactor is not None:
            from .financial_price_dependents import rebuild_norms

            rebuild_norms(book, targets)
        return True

    if not run_stage('datablocks', blocks):
        return 'waiting on data', 'live DataBlock updated during full financial publication'
    return 'complete', f'Full financial replay verified {sum(map(len, values.values()))} factor dates through {through}'


def _execute(db, guard, reserve, revision, *, handoff: ReplayHandoff | None = None,
             adjfactor: AdjfactorStep | None = None):
    legacy = revision == _REVISION

    def ledger_for(name):
        fallback = f'{revision}_{name}' if name in ('fcfe_values', 'reviewed_values', 'income_review', 'pit_review') else revision
        if revision in (_FULL_REVISION, REVIEWED_REPLAY):
            version = namespace(guard, name, f'{revision}_{name}')
            return Repair(db, guard, reserve, revision=version, scoped=True)
        version = namespace(guard, name, fallback)
        prior = receipt_revisions(guard, fallback, contract=name)
        return Repair(db, guard, reserve, revision=version, scoped=True, prior_revisions=prior)

    def run_stage(name, execute):
        ledger = ledger_for(name)

        def finish():
            if revision == REVIEWED_REPLAY:
                guard(stage=name, item='')
            if execute(ledger) is False:
                return False
            ledger.mark('complete', name)
            return True

        return stage(guard, name, name, revision, lambda: ledger.read('complete', name), finish)

    if revision in (_FULL_REVISION, REVIEWED_REPLAY):
        if handoff is not None:
            raise ValueError('An independent replay does not consume a handoff')
        if revision == REVIEWED_REPLAY and adjfactor is None and ledger_for('adjfactor').read('scope', 'inputs'):
            raise ValueError('Cannot drop the admitted adjfactor step on resume')
        return _full_outputs(guard, run_stage, ledger_for, reviewed=revision == REVIEWED_REPLAY, adjfactor=adjfactor)

    if not run_stage('pit_review', audit_conflicts):
        return 'waiting on data', 'financial disclosure checks pending'
    selection = None
    reports = getattr(guard, 'stage_reports', None)
    if not legacy and isinstance(reports, StageReports) and 'pit_focus' in (reports.job.stages or {}):
        if not run_stage('pit_focus', lambda book: audit_focus(book, ledger_for('values'))):
            return 'waiting on data', 'PIT selection comparison pending'
        focus = ledger_for('pit_focus')
        verify_focus(focus)
        selection = focus.read('scope', 'selection')
        if selection is None:
            raise RuntimeError('Missing financial selection audit')
    factors = {}
    by_category: dict[str, set[int]] = {}
    changed = {}
    prior_writes = _published_items(db, 'writes')
    priority_items: set[str] = set()

    pending: set[str] = set()
    stale: set[str] = set()

    def waiting(phase):
        return 'waiting on data', f'{phase}: {len(pending)} pending factor dates, sample={sorted(pending)[:5]}'

    def compare(phase, names, values, *, delta=None):
        # Preserve the original inventory, denominator and pre-upgrade receipts.
        def verify(ledger):
            covered = priority_items if phase in ('values', 'reviewed_values') else ()
            if delta is not None:
                covered = delta['reused']
            # A spawned worker uses the current default history formula, not
            # the parent process's strict history context for the old ledger.
            return _compare(ledger, guard, names, values, factors, allow_create=legacy and phase == 'fcfe_values',
                             parallel=not legacy, focus=delta.get('focus', ()) if delta else (),
                             covered=covered, targets=delta['targets'] if delta else None, pending=pending,
                             recheck=pending_rechecks(ledger, delta) if delta else ())

        if not run_stage(phase, verify):
            return False
        # Older stages may already have replaced the factor while statistics
        # and DataBlocks are still pending. Limit carryover to this frozen plan.
        writes = prior_writes.union(ledger_for(phase).receipts('writes'))
        for name in names:
            dates = (day for day in values[name] if f'{name}/{day}' in writes)
            changed[name] = sorted(set(changed.get(name, ())).union(dates))
        return True

    def review(phase, starts):
        reviewed = ledger_for(phase)
        values = reviewed.read('scope', 'reviewed')
        if values is None:
            first, last = bounds(guard, 0, None)
            values = {}
            for name, since in starts.items():
                guard(stage=phase, item=f'inventory/{name}')
                factor = FactorCalculator.get(name)
                if not legacy and name in EARNINGS_FACTORS:
                    since = 0  # The same-filing spread check has no interest-expense start date.
                if selection and name.startswith('roic_'):
                    since = min([since, *(start for key, intervals in selection['changes'].items()
                                          if key.startswith('indicator/roic/') for start, _ in intervals)])
                start = max(first, factor.init_date, since)
                values[name] = ([] if last and last < start else
                                list(map(int, factor.stored_dates(start=start, end=last))))
            reviewed.mark('scope', 'reviewed', values)
        factors.update({name: FactorCalculator.get(name) for name in values})
        delta = None
        if phase == 'income_review':
            options = {} if legacy else {'contract': _HISTORY_CONTRACT, 'selection': selection}
            delta = priority_plan(reviewed, ledger_for('values'), guard, values, **options)
        ready = compare(phase, list(values), values, delta=delta)
        if delta is not None:
            # Even a sealed stage with one stale date can prove independent
            # corrections. Outstanding checks still prohibit publication.
            record_corrections(reviewed, delta, values)
            if ready:
                stale.update(pending_rechecks(reviewed, delta))
                if stale:
                    return False
                reporter = getattr(guard, 'stage_reports', None)
                if isinstance(reporter, StageReports) and 'priority_evidence' in (reporter.job.stages or {}):
                    run_stage('priority_evidence', lambda audit: audit.mark(
                        'scope', 'verified', {'revision': reviewed.revision,
                                              'corrections': len(reviewed.receipts('corrections'))}))
        if phase == 'income_review':
            priority_items.update(f'{name}/{day}' for name, days in values.items() for day in days
                                  if f'{name}/{day}' not in pending)
        return ready

    priority_ready = review('income_review', _INCOME_REVIEW_START)
    if stale:
        return ('waiting on data', f'Completed income_review has {len(stale)} unresolved universe checks. '
                f'Advance income_review revision before publication, sample={sorted(stale)[:5]}')

    plan = ledger_for('values')
    manifest = plan.read('scope', 'manifest')
    if manifest is None:
        manifest = _freeze(guard, False, inherit_legacy=legacy)
        plan.mark('scope', 'manifest', manifest)
    free_cash = ledger_for('fcfe_values')
    free_manifest = free_cash.read('scope', 'manifest')
    if free_manifest is None:
        free_manifest = _freeze(guard, True, inherit_legacy=legacy)
        free_cash.mark('scope', 'manifest', free_manifest)
    factors.update({name: FactorCalculator.get(name) for name in manifest['values'] | free_manifest['values']})
    cash_ready = compare('fcfe_values', free_manifest['groups']['values'], free_manifest['values'])

    for phase, names in manifest['groups'].items():
        if phase == 'residuals':
            continue
        names = [name for name in names if not name.startswith('fcfetop_')]
        if not compare(phase, names, manifest['values']):
            return waiting(phase)
        if phase == 'values' and not (priority_ready and cash_ready):
            return waiting('financial inputs')
    # The old inventory predates some manual corrections. A new full inventory
    # covers these factors from inception, including both valuation layers.
    if legacy and not review('reviewed_values', _REVIEWED_START):
        return waiting('reviewed_values')

    reporter = getattr(guard, 'stage_reports', None)
    seal = legacy and isinstance(reporter, StageReports) and 'handoff' in (reporter.job.stages or {})
    by_category['style'] = _risk_stages(guard, run_stage, ledger_for, inherit_legacy=legacy,
                                        exposure_only=seal, handoff=handoff)

    if seal:
        def record(ledger):
            pending_stats: dict[str, dict[str, list[int]]] = {}
            pending_blocks: dict[str, list[int]] = {}
            for inventory in (manifest, free_manifest):
                for name, periods in inventory.get('pending_stats', {}).items():
                    selected = pending_stats.setdefault(name, {})
                    for period, days in periods.items():
                        selected[period] = sorted(set(selected.get(period, ())).union(days))
                for name, days in inventory.get('pending_blocks', {}).items():
                    pending_blocks[name] = sorted(set(pending_blocks.get(name, ())).union(days))
            transfer: HandoffScope = {
                'bounds': list(bounds(guard, 0, 99991231)),
                'revisions': {name: ledger_for(name).revision
                              for name in ('exposure', 'labels', 'statistics', 'datablocks')},
                'pending_stats': pending_stats,
                'pending_blocks': pending_blocks,
            }
            ledger.mark('scope', 'handoff', transfer)
            Logger.info('Financial replay handed outstanding risk, labels, statistics and DataBlocks to history replay')

        run_stage('handoff', record)
        return 'complete', 'Original financial calculations verified; downstream work transferred to history replay'

    DATAVENDOR.RISK.clear_all()
    regressions = ledger_for('exposure').read('scope', 'regression')
    if not run_stage('labels', lambda ledger: _labels(ledger, guard, regressions, handoff=handoff)):
        return 'waiting on data', 'incomplete residual return window'
    first, last = bounds(guard, 0, 99991231)
    for item in _published_items(db, 'label_writes'):
        key, day = item.split('/')
        if first <= int(day) <= last:
            by_category.setdefault('y' if key.endswith('_lag') else 'y_lag0', set()).add(int(day))
    # The upstream factor plan can predate the new exposure revision.
    # Freeze residuals separately so newly published dates are not skipped.
    residuals = ledger_for('residuals')
    residual_dates = residuals.read('scope', 'residuals')
    if residual_dates is None:
        residual_dates = {}
        for name in manifest['groups'].get('residuals', []):
            guard(stage='residuals', item=f'inventory/{name}')
            factor = factors[name]
            stored = factor.stored_dates(start=max(first, factor.init_date), end=last)
            residual_dates[name] = sorted(set(manifest['values'][name]).union(map(int, stored)))
        residuals.mark('scope', 'residuals', residual_dates)
    if not compare('residuals', list(residual_dates), residual_dates):
        return waiting('residuals')
    pending_stats = {name: dates for name, dates in manifest.get('pending_stats', {}).items()
                     if not name.startswith('fcfetop_')}
    pending_stats.update(free_manifest.get('pending_stats', {}))

    donor_values: dict[str, set[int]] = {}
    donor_categories: dict[str, set[int]] = {}
    if handoff:
        donor_categories['style'] = {day for day in handoff.exposure_scope()[1] if first <= day <= last}
        for item in _published_items(handoff.db, 'writes'):
            name, date = item.split('/')
            day = int(date)
            if first <= day <= last:
                donor_values.setdefault(name, set()).add(day)
        for name, dates in donor_values.items():
            donor_categories.setdefault(FactorCalculator.get(name).category1, set()).update(dates)
        for item in _published_items(handoff.db, 'label_writes'):
            key, date = item.split('/')
            day = int(date)
            if first <= day <= last:
                donor_categories.setdefault('y' if key.endswith('_lag') else 'y_lag0', set()).add(day)
        for name, periods in handoff.plan['pending_stats'].items():
            carried = pending_stats.setdefault(name, {})
            for period, dates in periods.items():
                carried[period] = sorted(set(carried.get(period, ())).union(day for day in dates if first <= day <= last))

    def statistics(ledger):
        selected = {name: sorted(set(changed.get(name, ())).union(donor_values.get(name, ())))
                    for name in set(changed) | set(donor_values) if changed.get(name) or donor_values.get(name)}
        for name in pending_stats:
            selected.setdefault(name, [])
        def reusable(name, period):
            return handoff.stat_dates(name, period).difference(changed.get(name, ())) if handoff else set()

        options = {'reusable': reusable} if handoff else {}
        _stats(ledger, [FactorCalculator.get(n) for n in sorted(selected)], selected, pending=pending_stats, **options)

    run_stage('statistics', statistics)
    for name, days in changed.items():
        by_category.setdefault(factors[name].category1, set()).update(days)

    def blocks(ledger):
        targets = ledger.read('scope', 'blocks')
        if targets is None:
            from src.data.preprocess.factor_sequence.schema import FACTORS

            # A changed exposure or daily factor also changes next-session IC/spread.
            # Refresh stock ages through the tail as 'never' may change indefinitely.
            revised = set(by_category['style'])
            donor_revised = set(donor_categories.get('style', ()))
            for factor in FACTORS:
                revised.update(changed.get(factor.lstrip('+-'), ()))
                donor_revised.update(donor_values.get(factor.lstrip('+-'), ()))
            carried: dict[str, set[int]] = {}
            for inventory in (manifest, free_manifest):
                for name, dates in inventory.get('pending_blocks', {}).items():
                    carried.setdefault(name, set()).update(dates)
            if handoff:
                for inventory in (handoff.plan['pending_blocks'], handoff.block_plan()):
                    for name, dates in inventory.items():
                        carried.setdefault(name, set()).update(day for day in dates if first <= day <= last)
            targets = {}
            for frame in _FRAMES:
                categories = set(by_category) | set(donor_categories) | {name.split('/')[1] for name in carried}
                if revised or donor_revised:
                    categories.update(('factorseq', 'factorperf'))
                for key in sorted(categories):
                    item = f'{frame}/{key}'
                    current = set(by_category.get(key, ()))
                    previous = set(donor_categories.get(key, ())).union(carried.get(item, ()))
                    guard(item=f'inventory/{item}')
                    with DataBlock.preprocess_lock(key, frame):
                        if not DataBlock.path_preprocess(key, frame).exists():
                            continue  # The initial build waits for this task.
                        live = set(map(int, DataBlock.preprocess_dates(key, frame)))
                    if key == 'factorseq':
                        if revised:
                            current.update(d for d in live if d >= min(revised))
                        if donor_revised:
                            previous.update(d for d in live if d >= min(donor_revised))
                    elif key == 'factorperf':
                        current.update(int(CALENDAR.td(d, 1)) for d in revised)
                        previous.update(int(CALENDAR.td(d, 1)) for d in donor_revised)
                    if handoff and previous:
                        previous -= handoff.published_block(frame, key)
                    selected = live.intersection(current | previous)
                    if selected:
                        targets[item] = sorted(selected)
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


def _run(guard, revision, *, adjfactor: AdjfactorStep | None = None):
    root = PATH.local / MACHINE.name / revision
    root.mkdir(parents=True, exist_ok=True)
    DATAVENDOR.clear_all()
    with closing(sqlite3.connect(root / 'progress.sqlite')) as db:
        if revision == _HISTORY_REVISION and isinstance(getattr(guard, 'stage_reports', None), StageReports):
            donor = root.parent / _REVISION / 'progress.sqlite'
            with closing(sqlite3.connect(f'{donor.as_uri()}?mode=ro', uri=True)) as source:
                handoff = ReplayHandoff(source, bounds(guard, 0, 99991231))
                return _execute(db, guard, disk_reserve_gib() * (1 << 30), revision, handoff=handoff)
        if adjfactor is not None:
            if revision != REVIEWED_REPLAY:
                raise ValueError('Adjfactor handoff requires an isolated v4 replay')
            return _execute(db, guard, disk_reserve_gib() * (1 << 30), revision, adjfactor=adjfactor)
        return _execute(db, guard, disk_reserve_gib() * (1 << 30), revision)


def run(guard, _slot: float) -> tuple[str, str]:
    """Finish the original factor comparisons and hand over downstream work."""
    with frozen_financial_replay():
        return _run(guard, _REVISION)


def run_history(guard, _slot: float) -> tuple[str, str]:
    """Compare stored partitions under restored filings and the new PIT history policy."""
    with financial_replay_legacy_inputs():
        return _run(guard, _HISTORY_REVISION)


def retired(guard, _slot: float) -> tuple[str, str]:
    """Keep the input dependency identity without opening either retired replay ledger."""
    return 'complete', f'Original financial replay retired. Outputs now require {_FULL_REVISION}.'


def run_full(guard, _slot: float) -> tuple[str, str]:
    """Start or resume the independent full replay with its own conflict evidence."""
    if active_financial_versions() is not None:
        raise RuntimeError('Reviewed financial versions require a separate replay generation')
    reports = getattr(guard, 'stage_reports', None)
    if reports is not None and reports.job.revision != _FULL_REVISION:
        raise RuntimeError(f'Financial replay requires task revision {_FULL_REVISION}')
    with financial_replay_legacy_inputs(), replay_conflict_archive():
        return _run(guard, _FULL_REVISION)


def run_reviewed(guard, *, adjfactor: AdjfactorStep | None = None) -> tuple[str, str]:
    """Run the reviewed policy only inside the explicit replay generation."""
    from src.ops.financial_version_replay import _IsolatedCheckpoint

    if not isinstance(guard, _IsolatedCheckpoint) or active_financial_versions() is None:
        raise RuntimeError('Reviewed versions require an isolated replay checkpoint')
    from src.data.containers.block_storage import raw_sources_only

    begin_review(guard)
    with raw_sources_only():
        if adjfactor is None:
            return _run(guard, REVIEWED_REPLAY)
        return _run(guard, REVIEWED_REPLAY, adjfactor=adjfactor)
