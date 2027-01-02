"""Replay stored factors affected by conflicting 2025 Beijing indicator filings."""
from __future__ import annotations

from contextlib import closing
import math
import sqlite3
from typing import Literal

import pandas as pd

from src.ops.financial_replay_review import compare_values
from src.ops.maintenance_stages import bounds, namespace, progress, receipt_revisions, stage
from src.ops.nightly_factor_repair import Repair, _stats
from src.ops.nightly_maintenance import disk_reserve_gib
from src.ops.scheduling.data_maintenance import show_progress
from src.data import DATAVENDOR
from src.data.loader import BS, CF, INDI, IS, financial_observation_cache
from src.ops.maintenance_stages import rebuild_data_block as rebuild_block
from src.data.loader.financial_data import financial_conflict_context
from src.data.util import DataBlock
from src.proj import MACHINE, PATH
from src.proj.db import DB
from src.proj.db.io.output_lock import output_lock
from src.res.factor.calculator import FactorCalculator

__all__ = ['run']

_REVISION = 'financial_indicators_2025_v1'
_END = 20261211
_FRAMES: tuple[Literal['fit', 'predict'], ...] = ('fit', 'predict')
_INPUTS = {
    'cash_ratio': ('ratio_cash',),
    'current_ratio': ('ratio_current',),
    'quick_ratio': ('ratio_quick',),
    'currentdebt_to_debt': ('liabcur_liab',),
    'ca_to_assets': ('assetcur_asset',),
    'tangible_asset': ('ebit_tangible_ttm',),
    'roic': ('roic_qtr', 'roic_ttm', 'roic_zscore'),
    'fcfe': tuple(f'fcfetop_{method}{suffix}' for method in ('qtr', 'ttm')
                  for suffix in ('', '_rank1y', '_rank3y')),
    'eps': ('eps_acce', 'eps_accv', 'eps_rank_delta', 'eps_yoy_zscore'),
    'gross_margin': (
        'npro_core_ratio', 'gp_margin_qtr', 'gp_margin_ttm', 'gp_margin_zscore', 'gp_ta_qtr',
        'gp_ta_ttm', 'gp_ta_zscore', 'sue_gp', 'sue_gp_reg', 'gp_qoq', 'gp_yoy', 'gp_ttm_yoy',
        'gp_margin_yoy', 'gp_margin_ttm_yoy', 'gp_acce', 'gp_accv', 'gp_margin_acce', 'gp_margin_accv',
        'gp_rank_delta', 'gp_margin_rank_delta', 'gp_ta_qoq_trend', 'gp_ta_yoy_trend',
        'gp_yoy_zscore', 'gp_margin_yoy_zscore',
    ),
    'profit_dedt': (
        'dedt_equ_ttm', 'dedt_sales_ttm', 'dedt_ta_ttm', 'dedt_acce', 'dedt_accv', 'dedt_rank_delta',
        'dedt_yoy_zscore', 'dedt_equ_yoy', 'dedt_equ_ttm_yoy', 'dedt_qoq', 'dedt_yoy', 'dedt_ttm_yoy',
        'etop_dedt_ttm', 'etop_dedt_ttm_rank1y', 'etop_dedt_ttm_rank3y', 'etop_augment', 'valuation_augment',
    ),
}
_AUGMENT = {'etop_augment': ('etop', 'etop_rank3y', 'etop_stability'),
            'valuation_augment': ('btop_augment', 'etop_augment', 'cfev_augment')}


def _freeze(guard):
    """Limit each factor to its own disputed fields and existing partitions."""
    affected: dict[str, dict[str, int]] = {field: {} for field in _INPUTS}
    guard(stage='values', item='inventory/20241231')
    annual = INDI.get(20241231, 'indicator')
    if annual.empty or 'invest_capital' not in annual:
        return None
    for period in (20250331, 20250630):
        guard(stage='values', item=f'inventory/{period}')
        raw = INDI.get(period, 'indicator')
        if raw.empty or any(access.get(period, access.SINGLE_TYPE).empty for access in (BS, CF, IS)):
            return None
        rows = raw.loc[raw.secid.between(920000, 929999) & raw.ann_date.notna()]
        flags = pd.to_numeric(rows.update_flag, errors='coerce').fillna(-1)
        latest = flags.groupby([rows.secid, rows.ann_date]).transform('max')
        groups = rows.loc[flags.eq(latest)].groupby(['secid', 'ann_date'])
        for field in _INPUTS.keys() & set(rows.columns):
            counts = groups[field].nunique(dropna=False)
            for secid, announced in counts[counts.gt(1)].index:
                targets = affected[field]
                key = str(int(secid))
                targets[key] = min(int(announced), targets.get(key, int(announced)))
    values = {}
    blocks = {}
    for field, names in _INPUTS.items():
        if not affected[field]:
            continue
        for name in names:
            guard(stage='values', item=f'inventory/{name}')
            factor = FactorCalculator.get(name)
            first = min(affected[field].values())
            start, end = bounds(guard, first, _END)
            days = factor.stored_dates(start=max(first, start), end=end)
            if len(days):
                values[name] = list(map(int, days))
                for frame in _FRAMES:
                    key = factor.category1
                    identity = f'blocks/{frame}/{key}'
                    if identity not in blocks:
                        guard(stage='values', item=f'inventory/{identity}')
                        with DataBlock.preprocess_lock(key, frame):
                            blocks[identity] = list(map(int, DataBlock.preprocess_dates(key, frame)))
    return {'affected': affected, 'values': values, 'blocks': blocks}


class ReplayUniverseError(ValueError):
    """A reproducible security-set mismatch, detected before writing."""


# Individually reviewed omissions outside the normal first-day rule.
# Map partition to (security, actual listing date, exchange), never to a factor value.
_REVIEWED_ENTRIES = {'liab_equ/20241231': (1391, 20241230, 'SZSE')}


def _listing_changes(item, day, removed, added, current, *, reconcile_listings=False):
    """Verify both sides even when the partition row count did not change."""
    desc = DB.load('information', 'description', missing_ok=False)
    rows = desc.loc[desc.secid.isin(removed.union(added)), ['secid', 'list_dt', 'delist_dt', 'exchange_name']]

    def dates(values: pd.Series) -> pd.Series:
        text = values.astype('string')
        return pd.to_datetime(text.where(text.str.fullmatch(r'[0-9]{8}')), format='%Y%m%d', errors='coerce')

    listed = dates(rows.list_dt)
    delisted = dates(rows.delist_dt)
    valid = ~rows.secid.duplicated(keep=False) & rows.exchange_name.isin(['SSE', 'SZSE', 'BSE'])
    today = pd.Timestamp(str(day))
    exits = rows.loc[valid & listed.lt(delisted) & delisted.le(today) & rows.secid.isin(removed)]
    active = valid & (delisted.gt(today) | rows.delist_dt.eq(99991231)) & rows.secid.isin(added)
    entries = rows.loc[active & listed.eq(today)]
    reviewed = _REVIEWED_ENTRIES.get(item) if reconcile_listings else None
    if reviewed and not len(removed) and added.tolist() == [reviewed[0]] and entries.empty:
        secid, listing, exchange = reviewed
        value = current.at[secid]
        if pd.notna(value) and math.isfinite(value):
            entries = rows.loc[active & listed.eq(pd.Timestamp(str(listing))) & listed.lt(today)
                               & rows.exchange_name.eq(exchange)]
    unresolved = removed.difference(exits.secid)
    unexpected = added.difference(entries.secid)
    if len(unresolved) or len(unexpected):
        raise ReplayUniverseError(f'{item} incomplete financial replay universe '
                                  f'(unexplained exits={unresolved[:8].tolist()}, entries={unexpected[:8].tolist()})')
    expected = pd.Index(DATAVENDOR.secid(day))
    if expected.empty or not expected.is_unique or len(current) != len(expected) or not expected.isin(current.index).all():
        raise ReplayUniverseError(f'{item} incomplete financial replay universe after checking listings')
    changes = {}
    for key, frame, column in [('delisted', exits, 'delist_dt'), ('listed', entries, 'list_dt')]:
        if not frame.empty:
            changes[key] = dict(zip(frame.secid.astype('int64').astype(str), frame[column].astype('int64'), strict=True))
    return changes


def _repair(ledger, factor, day, targets, *, allow_create=False, reconcile_listings=False, calculated=None):
    name = factor.factor_name
    item = f'{name}/{day}'
    if calculated is None:
        with financial_conflict_context(name, factor_day=day):
            calculated = factor.validate_value(factor(day), day, strict=True)
    current = calculated.set_index('secid')[name]
    path = factor.target_path(day)
    with output_lock(path):
        if not path.is_file():
            if not allow_create or targets is not None:
                raise FileNotFoundError(path)
            compare_values(ledger.guard, name, day, pd.Series(dtype=float), current)
            ledger.mark('writes', item, {'missing': 0, 'filled': int(current.count()), 'revised': 0})
            ledger.publish(calculated, factor.db_src, factor.db_key, day, guard=False)
            ledger.mark('values', item, True)
            return
        original = factor.load_factor(day)
        before = original.set_index('secid')[name]
        if targets is None and reconcile_listings and len(before.index) != 0:
            from .financial_roster import record

            if record(ledger.guard, name, day, before, current):
                ledger.mark('writes', item, {'roster': True})
                ledger.publish(calculated, factor.db_src, factor.db_key, day, guard=False)
                ledger.mark('values', item, True)
                return
        compare_values(ledger.guard, name, day, before, current)
        # Only ranks and standardized composites can transmit a change to peers.
        cross_section = targets is None or name.endswith('_rank_delta') or name in _AUGMENT
        changes = {}
        if not original.secid.is_unique or not current.index.is_unique:
            raise ReplayUniverseError(f'{item} duplicate securities in financial replay')
        old = pd.Index(original.secid)
        added = current.index.difference(old)
        removed = old.difference(current.index)
        if (targets is None or reconcile_listings) and (len(removed) or len(added)):
            # A targeted filing update is valid only on a stable universe.
            # Use the already calculated full result for a listing transition.
            cross_section = True
            changes = _listing_changes(item, day, removed, added, current, reconcile_listings=reconcile_listings)
            original = original.loc[~original.secid.isin(removed)].reset_index(drop=True)
            if len(added):
                # Use the actual strict result, including a legitimate first-day NaN.
                original = pd.concat([original, calculated.loc[calculated.secid.isin(added)]], ignore_index=True)
        elif targets is not None and (added.isin(targets).any() or (cross_section and (len(added) or len(removed)))):
            raise ReplayUniverseError(f'{item} missing securities in the replay')
        mask = original.secid.isin(current.index if cross_section else targets)
        selected = original.loc[mask, 'secid']
        if not selected.isin(current.index).all():
            raise ReplayUniverseError(f'{item} missing securities in the replay')
        previous = original.loc[mask, name]
        updated = selected.map(current)
        same = previous.eq(updated).fillna(False) | (previous.isna() & updated.isna())
        if any(date != day for date in changes.get('listed', {}).values()) and not same.all():
            raise ReplayUniverseError(f'{item} reviewed listing gap also changes existing values')
        if changes or not same.all():
            original.loc[mask, name] = updated
            validated = factor.validate_value(original, day, strict=True)
            # A restart after the atomic replace must still refresh statistics and blocks.
            ledger.mark('writes', item, {
                'missing': int((previous.notna() & updated.isna()).sum()),
                'filled': int((previous.isna() & updated.notna()).sum()),
                'revised': int((~same & previous.notna() & updated.notna()).sum()),
                **changes,
            })
            ledger.publish(validated, factor.db_src, factor.db_key, day, guard=False)
        ledger.mark('values', item, bool(ledger.read('writes', item)))


def _values(ledger, guard, manifest, factors):
    items = sorted((day, name) for name, days in manifest['values'].items() for day in days)
    done = ledger.receipts('values')
    count = sum(f'{name}/{day}' in done for day, name in items)
    show_progress(guard, 'factor_values', count, len(items), 'factor_dates')
    fields = {name: field for field, names in _INPUTS.items() for name in names}
    with financial_observation_cache():
        active_day = None
        for day, name in items:
            item = f'{name}/{day}'
            if item in done:
                continue
            guard(stage='values', item=item)
            if day != active_day:
                DATAVENDOR.data_storage_control()
                active_day = day
            for source in _AUGMENT.get(name, ()):
                if FactorCalculator.get(source).load_factor(day).empty:
                    return False
            targets = manifest['affected'][fields[name]]
            _repair(ledger, factors[name], day, [int(k) for k, first in targets.items() if day >= first])
            count += 1
            show_progress(guard, 'factor_values', count, len(items), 'factor_dates', last_completed=item)
            progress(guard, count, f'{count}/{len(items)} indicator factor dates verified')
    return True


def _execute(db, guard, reserve):
    def ledger_for(name):
        revision = namespace(guard, name, _REVISION)
        return Repair(db, guard, reserve, revision=revision, scoped=revision != _REVISION,
                      prior_revisions=receipt_revisions(guard, _REVISION, contract=name))

    values = ledger_for('values')
    manifest = values.read('scope', 'manifest')
    if manifest is None:
        manifest = _freeze(guard)
        if manifest is None:
            return 'waiting on data', '2024 annual indicators and 2025 first-quarter and half-year filings are required'
        values.mark('scope', 'manifest', manifest)
    factors = {name: FactorCalculator.get(name) for name in manifest['values']}

    def run_stage(name, ledger, execute):
        def finish():
            if execute() is False:
                return False
            ledger.mark('complete', name)
            return True

        return stage(guard, name, name, _REVISION, lambda: ledger.read('complete', name), finish)

    if not run_stage('values', values, lambda: _values(values, guard, manifest, factors)):
        return 'waiting on data', 'missing valuation input'
    receipts = values.receipts('values')
    changed = {name: [day for day in days if receipts.get(f'{name}/{day}')]
               for name, days in manifest['values'].items()}
    stats = ledger_for('statistics')
    run_stage('statistics', stats, lambda: _stats(stats, (f for n, f in factors.items() if changed[n]), changed))
    for frame in _FRAMES:
        for key in ('quality', 'value', 'earning', 'growth'):
            name = f'blocks/{frame}/{key}'
            days = {day for n, dates in changed.items() if factors[n].category1 == key for day in dates}
            days.intersection_update(manifest['blocks'].get(name, ()))
            ledger = ledger_for(name)

            def publish(frame: Literal['fit', 'predict'] = frame, key=key, days=days, ledger=ledger):
                return rebuild_block(ledger, ledger.revision, frame, key, repair_dates=days)

            if not run_stage(name, ledger, publish):
                return 'waiting on data', f'{name} changed during publication'
    total = sum(map(len, manifest['values'].values()))
    return 'complete', f'{sum(map(len, changed.values()))}/{total} indicator factor dates corrected'


def run(guard, _slot: float) -> tuple[str, str]:
    """Resume the 2025 Beijing filing replay without modifying vendor partitions."""
    root = PATH.local / MACHINE.name / _REVISION
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / 'progress.sqlite')) as db:
        return _execute(db, guard, disk_reserve_gib() * (1 << 30))
