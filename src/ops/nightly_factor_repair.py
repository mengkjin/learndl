"""Resume the historical stock-factor formula repair in the nightly window."""
from __future__ import annotations

__all__ = ['Repair', 'factor_formula_repair']

from collections import defaultdict
from collections.abc import Callable
from contextlib import closing
from itertools import batched
from pathlib import Path
from functools import partial
import os
import json
import sqlite3
from uuid import uuid4
from typing import Literal, cast

import pandas as pd
import portalocker

from src.ops.maintenance_stages import (
    StageReports, bounds, confirm_stage_group, namespace, progress, receipt_revisions, stage as report_stage,
    stat_receipt_dates,
)
from src.ops.nightly_maintenance import log_date_plan
from src.ops.factor_replay import parallel_values, worker_limit
from src.ops.factor_replay_worker import Profile, Value
from src.ops.scheduling.data_maintenance import Checkpoint, MaintenanceYield, checkpoint_item, show_progress
from src.data import DATAVENDOR
from src.data.download.other_source.rcquant.sec_none_migration import sync_directory, write_frame
from src.data.download.other_source.rcquant.storage import GIB, SpaceDeferred, check_space, frame_bytes
from src.data.loader.financial_data import financial_observation_cache, uses_frozen_financial_replay
from src.ops.maintenance_stages import rebuild_data_block as rebuild_block
from src.data.util import DataBlock
from src.proj import CALENDAR, DB, Logger, MACHINE, PATH
from src.proj.db.basic import dfHandler
from src.proj.db.interface.db_path import DBPath
from src.proj.db.io.output_lock import output_lock
from src.res.factor.calculator import FactorCalculator
from src.res.factor.defs.stock.level0.behavior import momentum_pead
from src.res.factor.defs.stock.level0.fundamental import (
    earning_classic, earning_sue, earning_tsreg, growth_acc, growth_classic, growth_long, growth_rankdelta,
    growth_trend, growth_yoyzscore, quality,
    valuation_dynamic, valuation_static,
)

_REVISION = 'stock_factor_formulas_v2'
_DEPENDENTS = (('btop_augment', 'cfev_augment', 'etop_augment'), ('valuation_augment',))
_INTRADAY = (
    'inday_amap_orig', 'inday_regain_conf_persist', 'inday_trend_avg', 'inday_trend_std',
    'inday_vwap_diff_hlvol', 'mom_high_volcv', 'inday_smart_money', 'inday_stupid_money',
    'inday_vol_utd', 'inday_vol_coefvar', 'inday_vol_end15min', 'inday_vol_st5min',
    'inday_volpct_phigh', 'inday_volpct_plow', 'inday_volpct_devhigh', 'vol_high_std',
    'inday_maxdd', 'inday_vardown_1min', 'vardown_intra5min', 'inday_vol_std_1min', 'inday_vol_std_5min',
)


def _factor_groups() -> tuple[tuple[str, ...], ...]:
    # Dividend yield and its one-year rank only read unchanged daily trade data.
    valuation = (
        name for name in valuation_static.__all__
        if name not in ('dtop', 'dtop_rank1y') and isinstance(cls := getattr(valuation_static, name), type)
        and issubclass(cls, FactorCalculator)
    )
    formulas = (
        *valuation, *valuation_dynamic.__all__, *earning_classic.__all__, *earning_sue.__all__, *earning_tsreg.__all__,
        *growth_acc.__all__, *growth_classic.__all__, *growth_long.__all__, *growth_rankdelta.__all__,
        *growth_trend.__all__, *growth_yoyzscore.__all__, *quality.__all__, *_INTRADAY, *momentum_pead.__all__,
        'outperform_sales', 'outperform_npro', 'sales_cagr1y_est', 'sales_cagr2y_est',
        'npro_cagr1y_est', 'npro_cagr2y_est', 'epg_est',
    )
    return (tuple(sorted(formulas)), *_DEPENDENTS)


class Repair:

    def __init__(self, db: sqlite3.Connection, guard, reserve: int, *, revision: str = _REVISION, scoped=False,
                 prior_revisions=()):
        self.db = db
        self.guard = guard
        self.reserve = reserve
        self.revision = revision
        self.block_wait_reason = ''
        self.prefix = f'{revision}/' if scoped else ''
        self.prior_revisions = tuple(prior_revisions)
        db.execute('CREATE TABLE IF NOT EXISTS checkpoints (stage TEXT, item TEXT, value TEXT,'
                   ' PRIMARY KEY (stage, item))')

    def read(self, stage, item):
        row = self.db.execute('SELECT value FROM checkpoints WHERE stage=? AND item=?', (self.prefix + stage, item)).fetchone()
        if row is None and (stage in {'factor', 'writes'} or
                            (stage == 'values' and item != 'complete')):
            for version in self.prior_revisions:
                row = self.db.execute('SELECT value FROM checkpoints WHERE stage=? AND item=?',
                                      (f'{version}/{stage}', item)).fetchone()
                if row is not None:
                    break
        return json.loads(row[0]) if row else None

    def mark(self, stage, item, value: bool | list[int] | dict = True):
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO checkpoints VALUES (?,?,?)', (self.prefix + stage, item, json.dumps(value)))

    def receipts(self, stage: str, *, exclude: str = '') -> dict:
        receipts = {}
        for prefix in [*(f'{revision}/' for revision in self.prior_revisions), self.prefix]:
            receipts.update((item, json.loads(value)) for item, value in self.db.execute(
                'SELECT item,value FROM checkpoints WHERE stage=? AND item<>?', (prefix + stage, exclude)))
        return receipts

    def check_space(self, path, write_bytes, *, operation):
        check_space(path, write_bytes, self.reserve, operation=operation)

    def covered_stats(self, factor, period):
        name = factor.factor_name
        sources = ((f'{revision}/stats', f'{revision}/stats-plan', name) for revision in self.prior_revisions)
        covered = stat_receipt_dates(self.db, sources, name, period)
        return covered.intersection(factor.stats_stored_dates().get(period, ())) if covered else covered

    def invalidate_derived(self, factor, day: int) -> None:
        """An input replaced between runs invalidates already staged descendants."""
        name = factor.factor_name
        affected = {name}
        if factor.category1 == 'value':
            affected.update(n for levels in _DEPENDENTS for n in levels)
        with self.db:
            for member in affected:
                if member != name:
                    self.db.execute('DELETE FROM checkpoints WHERE stage=? AND item=?',
                                    (self.prefix + 'factor', f'{member}/{day}'))
                self.db.execute('DELETE FROM checkpoints WHERE stage=? AND substr(item,1,?)=?',
                                (self.prefix + 'stats', len(member) + 1, f'{member}/'))
            for prefix in (f'fit/{factor.category1}', f'predict/{factor.category1}'):
                self.db.execute('DELETE FROM checkpoints WHERE stage=? AND (item=? OR substr(item,1,?)=?)',
                                (self.prefix + f'{self.revision}_block', prefix, len(prefix) + 1, f'{prefix}/'))

    def publish(self, frame: pd.DataFrame, src: str, key: str, date: int | None = None, *, guard=True) -> None:
        descriptor = DBPath(src, key)
        path = descriptor.path_exact(date)
        expected = dfHandler.reset_index_pandas(frame)
        self.check_space(path.parent, frame_bytes(expected), operation=f'publish {src}/{key}/{date}')
        backup = path.parent / f'.{self.revision}_backup' / path.name
        staged = path.with_name(f'.{path.stem}.{uuid4().hex}.repair{path.suffix}')
        try:
            write_frame(expected, staged)
            pd.testing.assert_frame_equal(pd.read_feather(staged), expected, check_exact=True)
            if guard:
                self.guard()
            if path.exists() and not backup.exists():
                backup.parent.mkdir(parents=True, exist_ok=True)
                os.link(path, backup)
                sync_directory(backup.parent)
            checkpoint = self.guard if isinstance(self.guard, Checkpoint) else None
            if checkpoint is not None:
                checkpoint.record_publication(path, staged)
            os.replace(staged, path)
            sync_directory(path.parent)
            descriptor.clear_date_cache()
            if checkpoint is not None:
                checkpoint.record_publication(path)
        finally:
            staged.unlink(missing_ok=True)


_Repair = Repair


def _fingerprint(path: Path) -> list[int]:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return []
    return [stat.st_ino, stat.st_size, stat.st_mtime_ns]


def _values(repair: Repair, group, manifest: dict[str, list[int]]) -> None:
    by_date = defaultdict(list)
    for factor in group:
        for day in manifest[factor.factor_name]:
            if not factor.factor_name.startswith('fcfetop_'):
                by_date[day].append(factor)

    written = 0
    done = 0
    total = sum(len(factors) for factors in by_date.values())
    guard = repair.guard
    show_progress(guard, 'factor_values', done, total, 'factor_dates')
    profile: Profile = 'formula_minute' if any(f.factor_name in _INTRADAY for f in group) else 'formula'
    by_name: dict[str, FactorCalculator] = {factor.factor_name: factor for factor in group}

    generation = guard.lease_generation if isinstance(guard, Checkpoint) else None
    dispatched: dict[tuple[int, str], list[int]] = {}

    def ready(day: int, name: str) -> bool:
        path = by_name[name].target_path(day)
        stamp = _fingerprint(path)
        if not stamp:
            raise FileNotFoundError(f'Historical factor disappeared: {path}')
        dispatched[day, name] = stamp
        return True

    def publish_value(day: int, name: str, frame: pd.DataFrame | None = None) -> bool:
        nonlocal done, written
        factor = by_name[name]
        key = f'{name}/{day}'
        path = factor.target_path(day)
        with output_lock(path):
            if not path.is_file():
                raise FileNotFoundError(f'Historical factor disappeared: {path}')
            if frame is None:
                frame = factor.validate_value(factor(day), day, strict=True)
            elif _fingerprint(path) != dispatched.pop((day, name)):
                raise MaintenanceYield(f'Formula target changed during calculation: {key}')
            if repair.read('factor', key):
                repair.invalidate_derived(factor, day)
            repair.publish(frame, factor.db_src, factor.db_key, day, guard=False)
            repair.mark('factor', key, _fingerprint(path))
        done += 1
        written += 1
        show_progress(guard, 'factor_values', done, total, 'factor_dates', last_completed=key)
        progress(guard, done, f'{done} formula values persisted')
        return True

    waiting: dict[int, list[str]] = {}
    for day, factors in sorted(by_date.items()):
        checkpoint_item(guard, str(day))
        for factor in factors:
            key = f'{factor.factor_name}/{day}'
            path = factor.target_path(day)
            if path.is_file() and _fingerprint(path) == repair.read('factor', key):
                done += 1
            else:
                waiting.setdefault(day, []).append(factor.factor_name)
    show_progress(guard, 'factor_values', done, total, 'factor_dates')
    # Spawned workers cannot inherit the frozen ledger's formula context.
    workers = 1 if uses_frozen_financial_replay() else worker_limit(guard, profile, len(waiting))
    if isinstance(guard, Checkpoint) and workers > 1:
        def publish(value: Value) -> bool:
            if value.frame is None:
                raise RuntimeError(f'Missing calculation for {value.name}/{value.day}')
            return publish_value(value.day, value.name, value.frame)

        parallel_values(guard, profile, waiting, workers, publish, ready=ready)
    else:
        with financial_observation_cache():
            for day, names in waiting.items():
                checkpoint_item(guard, str(day))
                minute_dates = set(map(int, CALENDAR.trailing(day, 20, 'td')))
                for collection in DATAVENDOR.MKLINE.pl_collections.values():
                    collection.retain_dates(minute_dates)
                for name in names:
                    checkpoint_item(guard, f'{name}/{day}')
                    publish_value(day, name)
                DATAVENDOR.data_storage_control()
    if isinstance(guard, Checkpoint) and guard.lease_generation != generation:
        # Priority work may have replaced either a reused date or an earlier
        # publication. Recheck without holding a writer lock across checkpoints.
        generation = guard.lease_generation
        for day, factors in sorted(by_date.items()):
            checkpoint_item(guard, f'revalidate/{day}')
            if generation != guard.lease_generation:
                raise MaintenanceYield('Formula revalidation interrupted by priority work')
            for factor in factors:
                key = f'{factor.factor_name}/{day}'
                stamp = _fingerprint(factor.target_path(day))
                if not stamp or stamp != repair.read('factor', key):
                    raise MaintenanceYield(f'Formula receipt changed during handoff: {key}')
    if written:
        Logger.info(f'Nightly formula repair wrote {written} factor dates through {max(waiting)}', vb_level=0)


def _stats(repair: Repair, factors, manifest: dict[str, list[int]], *,
           pending: dict[str, dict[str, list[int]]] | None = None,
           reusable: Callable[[str, str], set[int]] | None = None) -> None:
    done = 0
    for factor in factors:
        name = factor.factor_name
        # A saved plan or batch receipt cannot certify the active file's return version.
        stored = factor.stats_stored_dates()
        target_plan = repair.read('stats-plan', name)
        if target_plan is None:
            repair.guard()
            extra = (pending or {}).get(name, {})
            target_plan = {period: sorted(set(map(int, dates.intersect(manifest[name]))) | set(extra.get(period, [])))
                           for period, dates in stored.items()}
            repair.mark('stats-plan', name, target_plan)
        for period, target in target_plan.items():
            src = f'factor_stats_{period}'
            path = DB.path(src, factor.db_key)
            present = set(stored.get(period, ()))
            covered = repair.covered_stats(factor, period)
            if reusable is not None and path.is_file():
                covered |= reusable(name, period).intersection(present)
            step = f'{name}/{period}'
            completed = 0
            show_progress(repair.guard, step, completed, len(target), 'stat_dates')
            for batch in batched(map(int, target), 40):
                key = f'{name}/{period}/{batch[0]}-{batch[-1]}'
                checkpoint_item(repair.guard, key)
                reused = repair.read('stats', key) and path.is_file() and present.issuperset(batch)
                if not reused:
                    missing = [day for day in batch if day not in covered]
                    if missing:
                        factor.update_periodic_stats(period, missing, overwrite=True,
                                                     save=partial(repair.publish, guard=False), log_success=False, require_complete=True)
                    repair.mark('stats', key)
                done += len(batch)
                completed += len(batch)
                show_progress(repair.guard, step, completed, len(target), 'stat_dates', last_completed=key)
                if not reused:
                    progress(repair.guard, done, f'{done} statistics dates persisted')


def factor_formula_repair(guard, _slot: float, reserve_gib: int) -> tuple[str, str]:
    """Repair existing values before their statistics and published DataBlocks."""
    # Share the original lock across revisions, but replay even completed v1 manifests.
    root = PATH.local / MACHINE.name / 'stock_factor_formulas_v1'
    root.mkdir(parents=True, exist_ok=True)
    with portalocker.Lock(root / 'repair.lock', timeout=0), closing(sqlite3.connect(root / 'progress-v2.sqlite')) as db:
        tracked = isinstance(getattr(guard, 'stage_reports', None), StageReports)
        legacy = Repair(db, guard, reserve_gib * GIB)
        if not tracked and legacy.read('run', 'complete'):
            return 'complete', f'{_REVISION} previously published, skipping'
        groups = [[FactorCalculator.get(name) for name in group] for group in _factor_groups()]
        transfer = tracked and guard.stage_reports.job.stages['statistics']['revision'] == 'retired'
        factors = [factor for group in groups for factor in group]
        target = bounds(guard, None, None)
        scope_key = 'factors' if target == (None, None) else f'factors/{target[0]}-{target[1]}'
        manifest = legacy.read('run', scope_key)
        if manifest is None:
            manifest = {}
            for factor in factors:
                guard()
                manifest[factor.factor_name] = list(map(int, factor.stored_dates(start=target[0], end=target[1])))
            legacy.mark('run', scope_key, manifest)

        def ledger(contract, name=None):
            revision = namespace(guard, contract, _REVISION, name=name)
            return Repair(db, guard, reserve_gib * GIB, revision=revision, scoped=revision != _REVISION,
                          prior_revisions=receipt_revisions(guard, _REVISION, name=name, contract=contract))

        def finish_phase(repair, receipt, execute):
            execute()
            repair.mark('stage_complete', receipt)

        # The replay consumes the original run plan, even on a host that first
        # creates it after the old datablock stage has been retired.
        catalog = legacy if transfer else ledger('datablocks')
        block_key = scope_key.replace('factors', 'blocks', 1) if transfer else 'blocks'
        recorded_blocks = catalog.read('run', block_key)
        if recorded_blocks is None:
            keys = sorted({factor.category1 for factor in factors if manifest[factor.factor_name]})
            blocks = []
            for frame in ('fit', 'predict'):
                for key in keys:
                    with DataBlock.preprocess_lock(key, frame):
                        if DataBlock.path_preprocess(key, frame).exists():
                            blocks.append([frame, key])
            catalog.mark('run', block_key, {'targets': blocks})
        else:
            blocks = recorded_blocks['targets']
        if not tracked or recorded_blocks is None:
            for index, group in enumerate(groups):
                label = 'base formulas' if index == 0 else f'dependent formulas level {index}'
                log_date_plan(f'Nightly formula repair {label}',
                              {factor.factor_name: manifest[factor.factor_name] for factor in group})
            block_names = ', '.join(f'{frame}/{key}' for frame, key in blocks)
            Logger.info(f'Nightly formula repair DataBlock targets | {block_names or "none"}', vb_level=0)

        try:
            identities = ('base_formulas', 'first_dependents', 'second_dependents')
            for index, (name, group) in enumerate(zip(identities, groups, strict=True)):
                if transfer:
                    # Fresh hosts also compute the financial universe exactly once.
                    group = [factor for factor in group if factor.factor_name in (*_INTRADAY, 'dtop_stability')]
                repair = ledger(name)
                receipt = f'values-{index}' if repair.revision == _REVISION else name
                report_stage(guard, name, name, _REVISION, lambda: repair.read('stage_complete', receipt),
                             lambda: finish_phase(repair, receipt, lambda: _values(repair, group, manifest)))
            if transfer:
                return 'complete', 'Formula inputs verified; statistics and blocks consolidated in financial_replay'
            repair = ledger('statistics')
            report_stage(guard, 'statistics', 'statistics', _REVISION,
                         lambda: repair.read('stage_complete', 'statistics'),
                         lambda: finish_phase(repair, 'statistics', lambda: _stats(repair, factors, manifest)))
            for frame, key in blocks:
                if frame != 'fit' and frame != 'predict':
                    raise ValueError(f'Invalid DataBlock frame: {frame}')
                identity = f'{frame}/{key}'
                repair = ledger('datablocks', identity)
                relevant = [day for factor in factors if factor.category1 == key for day in manifest[factor.factor_name]]

                def publish(frame=frame, key=key, relevant=relevant, identity=identity, repair=repair):
                    if not relevant:
                        return True
                    repair_bounds = (min(relevant), max(relevant)) if isinstance(guard, Checkpoint) else None
                    source_stamps = None
                    if key == 'value':
                        source_stamps = {}
                        for revision in ('financial_pit_600816_v1', 'financial_pit_302132_v1'):
                            source = PATH.local / MACHINE.name / revision / 'progress.sqlite'
                            try:
                                source_stamps[revision] = source.stat().st_mtime_ns
                            except FileNotFoundError:
                                source_stamps[revision] = 0
                    if not rebuild_block(repair, repair.revision, cast(Literal['fit', 'predict'], frame), key,
                                         repair_bounds=repair_bounds, source_stamps=source_stamps):
                        return False
                    repair.mark('stage_complete', identity)
                    return True

                if not report_stage(guard, identity, 'datablocks', _REVISION,
                                    lambda: repair.read('stage_complete', identity) or
                                    (repair.revision == _REVISION and legacy.read('run', 'complete')), publish):
                    return 'waiting on data', f'{identity} is waiting for current dates'
            confirm_stage_group(guard, 'datablocks')
        except SpaceDeferred as exc:
            return 'space deferred', str(exc)
        finally:
            DATAVENDOR.MKLINE.clear_all()
        count = sum(map(len, manifest.values()))
        if not tracked:
            legacy.mark('run', 'complete', {'factor_dates': count})
        return 'complete', f'{count} historical factor dates verified'
