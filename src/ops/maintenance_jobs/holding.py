"""Replay corrected point-in-time fund holdings on a frozen production calendar."""
from __future__ import annotations

__all__ = ['run']

from contextlib import closing
from itertools import batched
from functools import partial
import sqlite3

import pandas as pd

from src.ops.maintenance_stages import (
    StageReports, bounds, confirm_stage_group, namespace, progress, receipt_revisions, stage as report_stage,
    stage_changed,
)
from src.ops.nightly_factor_repair import Repair
from src.ops.factor_replay import parallel_values, worker_limit
from src.ops.factor_replay_worker import Value
from src.ops.scheduling.data_maintenance import Checkpoint, show_progress
from src.ops.nightly_maintenance import disk_reserve_gib
from src.ops.maintenance_stages import rebuild_data_block as rebuild_block
from src.data.util import DataBlock
from src.proj import CALENDAR, PATH, MACHINE, Logger
from src.proj.db.io.output_lock import output_lock
from src.res.factor.calculator import FactorCalculator
from src.res.factor.calculator.factor_families import factor_family
from src.res.factor.defs.stock.level0.moneyflow import holding

REVISION = 'holding_disclosures_v1'


def _same(previous, current) -> bool:
    try:
        pd.testing.assert_frame_equal(previous.sort_values('secid').reset_index(drop=True),
                                      current.sort_values('secid').reset_index(drop=True),
                                      check_exact=True, check_dtype=False, check_like=True)
    except AssertionError:
        return False
    return True


def _values(repair, guard, manifest, factors):
    values = manifest['values']
    total = sum(len(names) for _, names in values)
    if not repair.read('values', 'complete'):
        family = factor_family(holding.__all__[0])
        if family is None:
            raise RuntimeError('Holding factor family is missing')
        receipts = repair.receipts('values', exclude='complete')
        done = {f'{name}/{day}': receipts[f'{name}/{day}'] for day, names in values for name in names
                if f'{name}/{day}' in receipts and factors[name].target_path(day).is_file()}
        show_progress(guard, 'factor_values', len(done), total, 'factor_dates')
        unavailable = []
        waiting = {day: selected for day, names in values
                   if (selected := [name for name in names if f'{name}/{day}' not in done])}

        def publish(value: Value) -> bool:
            day, factor = value.day, factors[value.name]
            item = f'{value.name}/{day}'
            current = value.frame
            if current is None:
                unavailable.append(f'{item}: {value.error}')
                return False
            path = factor.target_path(day)
            with output_lock(path):
                previous = factor.load_factor(day) if path.is_file() else None
                intent = repair.read('writes', item)
                if previous is not None and _same(previous, current):
                    status = intent or 'checked'
                else:
                    status = intent or ('changed' if previous is not None else 'filled')
                    repair.mark('writes', item, status)
                    repair.publish(current, factor.db_src, factor.db_key, day, guard=False)
                repair.mark('values', item, status)
            done[item] = status
            show_progress(guard, 'factor_values', len(done), total, 'factor_dates', last_completed=item)
            progress(guard, len(done), f'{len(done)} holding values verified')
            return True

        workers = worker_limit(guard, 'holding', len(waiting))
        if isinstance(guard, Checkpoint) and workers > 1:
            parallel_values(guard, 'holding', waiting, workers, publish)
        else:
            for day, pending in waiting.items():
                guard(stage='values', item=str(day), completed=len(done), total=total)
                with family.context(day, tuple(pending)):
                    for name in pending:
                        guard(stage='values', item=f'{name}/{day}', completed=len(done), total=total)
                        factor = factors[name]
                        try:
                            current = factor.validate_value(factor(day), day, strict=True)
                        except (FileNotFoundError, ValueError) as exc:
                            publish(Value(day, name, None, str(exc)))
                        else:
                            publish(Value(day, name, current))
        if unavailable:
            Logger.warning(f'{len(unavailable)} holding factor dates remain pending; first {unavailable[:10]}')
            repair.mark('run', 'pending', {'reason': f'{len(unavailable)} pending ({unavailable[0]})'})
            return False
        repair.mark('values', 'complete')



def _stats(repair, guard, manifest, factors, changed):
    done = 0
    if not repair.read('stats', 'complete'):
        for name, factor in factors.items():
            if not changed[name]:
                continue
            job = 'stats-plan'
            targets = repair.read(job, name)
            if targets is None:
                targets = {period: sorted(set(map(int, dates)) & set(changed[name]))
                           for period, dates in factor.stats_target_dates(end=manifest['end'], overwrite=True).items()}
                repair.mark(job, name, targets)
            for period in ('daily', 'weekly'):
                dates = targets.get(period, [])
                covered = repair.covered_stats(factor, period)
                step = f'{name}/{period}'
                completed = 0
                show_progress(guard, step, completed, len(dates), 'stat_dates')
                for batch in batched(dates, 20):
                    key = f'{name}/{period}/{batch[0]}-{batch[-1]}'
                    guard(stage='stats', item=key)
                    if repair.read('stats', key):
                        done += len(batch)
                        completed += len(batch)
                        show_progress(guard, step, completed, len(dates), 'stat_dates', last_completed=key)
                        continue
                    missing = [day for day in batch if day not in covered]
                    if missing:
                        factor.update_periodic_stats(period, missing, overwrite=True, save=partial(repair.publish, guard=False),
                                                     log_success=False, require_complete=True)
                    repair.mark('stats', key)
                    done += len(batch)
                    completed += len(batch)
                    show_progress(guard, step, completed, len(dates), 'stat_dates', last_completed=key)
                    progress(guard, done, f'{done} holding statistics dates persisted')
        repair.mark('stats', 'complete')


def _execute(repair, guard):
    tracked = isinstance(getattr(guard, 'stage_reports', None), StageReports)
    if not tracked and repair.read('run', 'complete'):
        return 'complete', f'{REVISION} previously published'
    factors = {name: FactorCalculator.get(name) for name in holding.__all__}
    start, end = bounds(guard, None, None)
    scope = 'manifest' if start is None else f'manifest/{start}-{end}'
    manifest = repair.read('run', scope)
    if manifest is None:
        end = end if end is not None else int(CALENDAR.updated())
        names_by_day: dict[int, list[str]] = {}
        for name, factor in factors.items():
            guard(stage='values', item=f'inventory {name}')
            dates = set(map(int, factor.target_dates(start=start, end=end, overwrite=True)))
            dates.update(map(int, factor.stored_dates(start=start, end=end)))
            for day in dates:
                names_by_day.setdefault(day, []).append(name)
        manifest = {'values': [[day, sorted(names)] for day, names in sorted(names_by_day.items())],
                    'end': end, 'start': min(names_by_day, default=end),
                    'blocks': [frame for frame in ('fit', 'predict')
                               if DataBlock.path_preprocess('holding', frame).exists()]}
        repair.mark('run', scope, manifest)

    def ledger(contract, name=None):
        revision = namespace(guard, contract, REVISION, name=name)
        if revision == REVISION:
            return repair
        return Repair(repair.db, guard, repair.reserve, revision=revision, scoped=True,
                      prior_revisions=receipt_revisions(guard, REVISION, name=name, contract=contract))

    values = ledger('values')
    if not report_stage(guard, 'values', 'values', REVISION, lambda: values.read('values', 'complete'),
                        lambda: _values(values, guard, manifest, factors)):
        pending = values.read('run', 'pending')
        return 'waiting on data', pending['reason'] if isinstance(pending, dict) else 'holding values pending'
    receipts = values.receipts('values', exclude='complete')
    outcomes = {f'{name}/{day}': receipts[f'{name}/{day}'] for day, names in manifest['values'] for name in names
                if f'{name}/{day}' in receipts}
    changed: dict[str, list[int]] = {name: [] for name in factors}
    for item, value in outcomes.items():
        if value in ('changed', 'filled'):
            name, day_key = item.split('/')
            changed[name].append(int(day_key))
    stats = ledger('stats')
    has_changes = any(changed.values())
    refresh_stats = stage_changed(guard, 'stats', 'stats')
    if has_changes or refresh_stats:
        dates = changed
        if refresh_stats:
            dates = {name: [] for name in factors}
            for day, names in manifest['values']:
                for name in names:
                    dates[name].append(day)
        report_stage(guard, 'stats', 'stats', REVISION, lambda: stats.read('stats', 'complete'),
                     lambda: _stats(stats, guard, manifest, factors, dates))
    else:
        confirm_stage_group(guard, 'stats')

    def publish(blocks, frame):
        blocks.block_wait_reason = ''
        if not tracked:
            guard(stage='blocks', item=f'{frame}/holding')
        if not rebuild_block(blocks, blocks.revision, frame, 'holding',
                             repair_bounds=(manifest['start'], manifest['end'])):
            return False
        blocks.mark('blocks', frame)
        return True

    for frame in manifest['blocks']:
        name = f'{frame}/holding'
        if not has_changes and not stage_changed(guard, name, 'blocks'):
            continue
        blocks = ledger('blocks', name)
        if not report_stage(guard, name, 'blocks', REVISION, partial(_block_done, blocks, frame),
                            partial(publish, blocks, frame)):
            return 'waiting on data', blocks.block_wait_reason or f'{name} changed during publication'
    confirm_stage_group(guard, 'blocks')
    detail = ', '.join(f'{key}={list(outcomes.values()).count(key)}' for key in ('checked', 'changed', 'filled'))
    if not tracked:
        repair.mark('run', 'complete', detail)
    return 'complete', detail


def _block_done(ledger, frame):
    return ledger.read('blocks', frame) or ledger.read('blocks', 'complete')


def run(guard, _slot: float) -> tuple[str, str]:
    """Audit, repair and publish the complete 12-factor production family."""
    root = PATH.local / MACHINE.name / REVISION
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / 'progress.sqlite')) as db:
        return _execute(Repair(db, guard, disk_reserve_gib() * (1 << 30), revision=REVISION), guard)
