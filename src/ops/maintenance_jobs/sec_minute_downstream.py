"""Replay minute consumers in dependency order after the source revision is published."""
from __future__ import annotations

__all__ = [
    'RESUME_REVISION',
    'HF_KEYS',
    'rebuild_minute_consumers',
]

from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from functools import partial
from itertools import batched, groupby
from time import perf_counter
from typing import Literal, cast

import pandas as pd

from src.ops.factor_replay import parallel_values, worker_limit
from src.ops.factor_replay_worker import Profile, Value
from src.ops.maintenance_stages import (
    bounds as maintenance_bounds, confirm_stage_group, namespace, progress, receipt_revisions, stage as report_stage,
    stat_receipt_dates,
)
from src.proj.log.date_plan import log_date_plan
from src.ops.maintenance_stages import rebuild_data_block as rebuild_block
from src.data.preprocess.nightly_rebuild import retire_60m
from src.proj import CALENDAR, DB, Logger
from src.ops.scheduling.data_maintenance import Checkpoint, checkpoint_item, show_progress
from src.proj.db.basic import dfHandler
from src.proj.db.interface.db_path import DBPath
from src.proj.db.io.output_lock import output_lock

from src.data.download.other_source.rcquant.sec_none_migration import MINUTE_DATABLOCKS

# The 181 stock dates were republished to repair receipts for the same input data.
RESUME_REVISION = 'minute_consumers_v1_a15085f58a41f51a'

HF_KEYS = ('hf_correlation', 'hf_liquidity', 'hf_momentum', 'hf_volatility')


def _save_frame(job, frame, src, key, date=None):
    if frame.empty:
        raise ValueError(f'{src}/{key} produced no rows for {date}')
    descriptor = DBPath(src, key)
    job.write_frame(frame, descriptor.path_exact(date))
    descriptor.clear_date_cache()


def _save_daily(job, frame, src, key, date):
    with output_lock(DB.path(src, key, date)):
        _save_frame(job, frame, src, key, date)


@contextmanager
def _month_progress(label, month):
    start = perf_counter()
    counts = {'written': 0, 'reused': 0}
    try:
        yield counts
    finally:
        if counts['written']:
            Logger.stdout(f'Nightly {label} {month}: {counts["written"]} written, '
                          f'{counts["reused"]} reused, {perf_counter()-start:.1f}s')


def _receipt(job, stage, item):
    if job.read(stage, item):
        return True
    suffix = stage.rsplit('_', 1)[-1]
    return any(job.read(f'{revision}_{suffix}', item) for revision in receipt_revisions(job.guard, RESUME_REVISION))


def _tables(job, stage, start, end):
    from src.res.derived.daily_risk import DailyRiskUpdater as DailyRisk, calc_daily_risk
    from src.res.derived.market_daily_risk import MarketDailyRiskUpdater as MarketRisk

    plan = job.read(stage, 'targets') if isinstance(job.guard, Checkpoint) else None
    if plan is None:
        source_dates = DB.dates('trade', '5min', use_alt=True)
        plan = {'daily': list(map(int, source_dates.slice(start=max(start, DailyRisk.START_DATE), end=end))),
                'market': list(map(int, source_dates.slice(start=max(start, MarketRisk.START_DATE), end=end)))}
        if isinstance(job.guard, Checkpoint):
            job.mark(stage, 'targets', plan)
    daily = [day for day in plan['daily']
             if not (_receipt(job, stage, f'exposure/daily_risk/{day}') and
                     DB.path(DailyRisk.DB_SRC, DailyRisk.DB_KEY, day).is_file())]
    market_frame = DB.load(MarketRisk.DB_SRC, MarketRisk.DB_KEY, vb_level='never')
    market_present = set() if market_frame.empty else set(dfHandler.reset_index_pandas(market_frame)['date'])
    market = [day for day in plan['market']
              if not (_receipt(job, stage, f'market_daily/risk/{day}') and day in market_present)]
    log_date_plan('Nightly risk plan', {'exposure/daily_risk': daily, 'market_daily/risk': market})

    total = len(plan['daily']) + len(plan['market'])
    done = total - len(daily) - len(market)
    show_progress(job.guard, 'risk_tables', done, total, 'table_dates')
    for month, days in groupby(daily, key=lambda day: day // 100):
        with _month_progress('exposure/daily_risk', month) as counts:
            for day in days:
                item = f'exposure/daily_risk/{day}'
                checkpoint_item(job.guard, item)
                _save_daily(job, calc_daily_risk(day), DailyRisk.DB_SRC, DailyRisk.DB_KEY, day)
                job.mark(stage, f'exposure/daily_risk/{day}')
                counts['written'] += 1
                done += 1
                show_progress(job.guard, 'risk_tables', done, total, 'table_dates', last_completed=item)
                progress(job.guard, done, f'{done} risk table dates persisted')
    for month, days in groupby(market, key=lambda day: day // 100):
        with _month_progress('market_daily/risk', month) as counts:
            for dates in batched(days, 10):
                item = f'market_daily/risk/{dates[0]}–{dates[-1]}'
                checkpoint_item(job.guard, item)
                data = pd.concat([MarketRisk.calculate(day, backend='polars') for day in dates])
                if set(data['date']) != set(dates):
                    raise ValueError(f'Market risk did not cover all required dates {dates}')
                MarketRisk.append_result(data, save=partial(_save_frame, job))
                for day in dates:
                    job.mark(stage, f'market_daily/risk/{day}')
                counts['written'] += len(dates)
                done += len(dates)
                show_progress(job.guard, 'risk_tables', done, total, 'table_dates', last_completed=item)
                progress(job.guard, done, f'{done} risk table dates persisted')


def _factor_value_plan(job, stage, label, factors, start, end):
    pending_by_day = defaultdict(list)
    reused = Counter()
    dates_by_name = {}
    for factor in factors:
        job.guard()
        name = factor.factor_name
        dates_by_name[name] = pending_dates = []
        target_key = f'targets/{name}'
        targets = job.read(stage, target_key) if isinstance(job.guard, Checkpoint) else None
        if targets is None:
            targets = list(map(int, factor.target_dates(start=start, end=end, overwrite=True)))
            if isinstance(job.guard, Checkpoint):
                job.mark(stage, target_key, targets)
        for day in targets:
            item = f'{name}/{day}'
            if _receipt(job, stage, item) and DB.path(factor.db_src, factor.db_key, day).is_file():
                reused[day // 100] += 1
            else:
                pending_dates.append(day)
                pending_by_day[day].append(factor)
    log_date_plan(f'Nightly {label} plan (target through {end})', dates_by_name)
    return pending_by_day, reused


def _factor_values(job, stage, label, plan):
    from src.data import DATAVENDOR
    from src.res.factor.calculator.factor_families import group_factor_families
    from src.res.factor.defs.stock.level0.highfreq.hf_correlation import shared_correlation_window

    by_date, reused = plan
    if by_date:
        first = min(by_date)
        names = ', '.join(factor.factor_name for factor in by_date[first])
        Logger.info(f'Nightly {label} starting {first} | {len(by_date[first])} pending | {names}', vb_level=0)

    summaries = {}
    done = sum(reused.values())
    total = done + sum(map(len, by_date.values()))
    show_progress(job.guard, 'factor_values', done, total, 'factor_dates')
    profiles: dict[str, Profile] = {'minute correlations': 'correlations', 'minute factors': 'minute'}
    profile = profiles.get(label, 'umr')
    workers = worker_limit(job.guard, profile, len(by_date))

    def publish(factor, day, data):
        nonlocal done
        item = f'{factor.factor_name}/{day}'
        _save_daily(job, data, factor.db_src, factor.db_key, day)
        job.mark(stage, item)
        done += 1
        show_progress(job.guard, 'factor_values', done, total, 'factor_dates', last_completed=item)
        progress(job.guard, done, f'{done} factor dates persisted')
        return True

    if workers > 1 and isinstance(job.guard, Checkpoint):
        factors = {factor.factor_name: factor for group in by_date.values() for factor in group}
        pending = {day: tuple(factor.factor_name for members in
                              group_factor_families(group, lambda f: f.factor_name).values() for factor in members)
                   for day, group in by_date.items()}

        def publish_result(value: Value) -> bool:
            if value.frame is None:
                raise RuntimeError(f'Missing calculation for {value.name}/{value.day}')
            return publish(factors[value.name], value.day, value.frame)

        parallel_values(job.guard, profile, pending, workers, publish_result)
        return
    try:
        for month, days in groupby(sorted(by_date), key=lambda d: d // 100):
            with _month_progress(label, month) as counts:
                counts['reused'] = reused[month]
                for day in days:
                    job.guard()
                    pending = by_date[day]
                    if label == 'minute factors':
                        # Keep overlapping inputs across consecutive targets without accumulating history.
                        keep = set(CALENDAR.trailing(day, 20, 'td'))
                        for collection in DATAVENDOR.MKLINE.pl_collections.values():
                            collection.retain_dates(keep)
                    window = nullcontext()
                    if label == 'minute correlations':
                        window = shared_correlation_window(summaries, day, pending, job.guard)
                    with window:
                        for family, members in group_factor_families(pending, lambda factor: factor.factor_name).items():
                            with family.context(day, tuple(factor.factor_name for factor in members)):
                                for factor in members:
                                    item = f'{factor.factor_name}/{day}'
                                    checkpoint_item(job.guard, item)
                                    data = factor.validate_value(factor(day), day, strict=True)
                                    publish(factor, day, data)
                                    counts['written'] += 1
                    DATAVENDOR.data_storage_control()
    finally:
        DATAVENDOR.MKLINE.clear_all()


def _factor_stats(job, stage, factor, start, end, done=0):
    name = factor.factor_name
    stored = factor.stats_stored_dates()
    target_key = f'stats_targets/{name}'
    targets = job.read(stage, target_key) if isinstance(job.guard, Checkpoint) else None
    if targets is None:
        targets = {period: list(map(int, dates))
                   for period, dates in factor.stats_target_dates(start, end, overwrite=True).items()}
        if isinstance(job.guard, Checkpoint):
            job.mark(stage, target_key, targets)
    for period, dates in targets.items():
        present = set(stored[period])
        sources = [(f'{revision}_factors', f'{revision}_factors', target_key)
                   for revision in receipt_revisions(job.guard, RESUME_REVISION)]
        covered = stat_receipt_dates(job.db, sources, name, period) & present if sources else set()
        # Preserve the existing 40-date keys. A receipt alone cannot restore a missing stats file.
        batches = batched(map(int, dates), 40)
        step = f'{name}/{period}'
        completed = 0
        show_progress(job.guard, step, completed, len(dates), 'stat_dates')
        for month, month_batches in groupby(batches, key=lambda batch: batch[-1] // 100):
            with _month_progress(f'{name} {period} stats', month) as counts:
                for batch in month_batches:
                    item = f'{name}/{period}/{batch[0]}-{batch[-1]}'
                    checkpoint_item(job.guard, item)
                    if job.read(stage, item) and present.issuperset(batch):
                        counts['reused'] += len(batch)
                        done += len(batch)
                        completed += len(batch)
                        show_progress(job.guard, step, completed, len(dates), 'stat_dates', last_completed=item)
                        continue
                    pending = [day for day in batch if day not in covered]
                    if pending:
                        factor.update_periodic_stats(period, pending, overwrite=True,
                                                     save=partial(_save_frame, job), log_success=False, require_complete=True)
                    job.mark(stage, item)
                    counts['written'] += len(pending)
                    counts['reused'] += len(batch) - len(pending)
                    done += len(batch)
                    completed += len(batch)
                    show_progress(job.guard, step, completed, len(dates), 'stat_dates', last_completed=item)
                    progress(job.guard, done, f'{done} factor statistics dates persisted')
    return done


def _factor_groups():
    from src.res.factor.calculator.factor_calc import (
        FactorCalculator, HfCorrelationFactor, HfLiquidityFactor, HfMomentumFactor, HfVolatilityFactor,
    )
    from src.res.factor.defs.stock.level1.behavior._umr_inputs import UMR_FAMILY
    umr_label = f'{UMR_FAMILY.name.upper()} factors'
    groups = {'minute correlations': [], 'minute factors': [], umr_label: []}
    for factor in FactorCalculator.iter(meta_type='stock', updatable=True):
        if isinstance(factor, HfCorrelationFactor) and hasattr(factor, 'daily_expression'):
            groups['minute correlations'].append(factor)
        elif isinstance(factor, (HfCorrelationFactor, HfLiquidityFactor, HfMomentumFactor, HfVolatilityFactor)):
            groups['minute factors'].append(factor)
        elif factor.factor_name in UMR_FAMILY.members:
            groups[umr_label].append(factor)

    return groups


def _review_production(factors):
    """Resolve the declared production consumers of the repaired inputs."""
    from src.proj import PATH
    import yaml

    strategy = PATH.main / 'configs/strategy'
    configured = yaml.safe_load((strategy / 'model.yaml').read_text())
    models = {entry['name'] for key in ('prediction', 'hidden_extraction')
              for entry in configured.get(key, {}).values()}
    verified_daily = set()
    for model in models:
        path = PATH.main / 'models/nn' / model / 'configs/production.yaml'
        if path.is_file():
            config = yaml.safe_load(path.read_text())['model']
            if config.get('input.type') == 'data' and config.get('input.data.types') in ('day', ['day']):
                verified_daily.add(model)
    ports = yaml.safe_load((strategy / 'trading_port.yaml').read_text()).get('trading_ports', {})
    alphas = set()
    for port in ports.values():
        names = port['alpha']
        alphas.update(names if isinstance(names, list) else names.split(','))
    affected = alphas.intersection({f'factor@{name}' for name in factors})
    # The current production portfolios use these external sell-side inputs and
    # a daily-only GRU. Require an explicit replay mapping if production changes.
    known = {'factor@ht_master_combined', 'factor@hy_scores_v5', 'factor@df_scores_v3',
             *configured.get('prediction', {})}
    if models - verified_daily or affected or alphas - known:
        raise RuntimeError(f'Nightly needs production replay mapping for {sorted(models - verified_daily | affected | (alphas - known))}')
    Logger.stdout('Nightly production dependency check: daily-only models and externally supplied alphas')
    return {'models': sorted(models), 'portfolios': sorted(ports), 'replayed': []}


def rebuild_minute_consumers(job, bounds):
    revision = RESUME_REVISION
    start, previous_end = bounds
    tracked = isinstance(job.guard, Checkpoint)
    start, end = maintenance_bounds(job.guard, start, previous_end if tracked else max(previous_end, int(CALENDAR.updated())))
    Logger.info(f'Minute downstream plan | {revision} | {start}–{end}', vb_level=0)
    keys = (*MINUTE_DATABLOCKS, 'market', 'minc', 'mincr', *HF_KEYS, 'momentum')
    groups = _factor_groups()
    if not any(groups.values()):
        raise RuntimeError('Nightly factor registry contains no minute-derived factors')

    def checked(identity, contract, execute):
        stage_revision = namespace(job.guard, contract, revision, name=identity)
        flags = f'{stage_revision}_stage_complete'
        legacy_identity = identity.replace('_', ' ', 2) if identity.startswith(('minute_', 'umr_')) else identity
        if identity.startswith('block_'):
            legacy_identity = identity.removeprefix('block_')
        if identity.startswith('umr_'):
            legacy_identity = legacy_identity.replace('umr', 'UMR', 1)

        def run():
            if execute(stage_revision) is False:
                return False
            if tracked:
                job.mark(flags, identity)
            return True

        def recorded():
            if not tracked:
                return False
            if job.read(flags, identity) or job.read(flags, legacy_identity):
                return True
            return (stage_revision == revision or identity == 'production_review') and job.read(stage_revision, 'complete_v2')

        return report_stage(job.guard, identity, contract, revision, recorded, run)

    if not tracked and end > previous_end:
        job.mark(revision, 'bounds', [start, end])
    if tracked and not job.read(f'{revision}_stage_complete', 'unadjusted_source'):
        job.mark(f'{revision}_stage_complete', 'unadjusted_source')
    checked('risk_tables', 'risk_tables', lambda rev: _tables(job, f'{rev}_tables', start, end))
    if (start, end) == tuple(bounds) or not tracked:
        checked('retire_60m', 'retire_60m', lambda rev: retire_60m(job, rev))
    for label, factors in groups.items():
        name = label.lower().replace(' ', '_')
        if not factors:
            confirm_stage_group(job.guard, f'{name}/values')
            confirm_stage_group(job.guard, f'{name}/statistics')
            continue
        checked(f'{name}/values', f'{name}/values', lambda rev: _factor_values(
            job, f'{rev}_factors', label, _factor_value_plan(job, f'{rev}_factors', label, factors, start, end)))

        def statistics(rev):
            done = 0
            for factor in factors:
                if tracked:
                    done = _factor_stats(job, f'{rev}_factors', factor, start, end, done)
                else:
                    _factor_stats(job, f'{rev}_factors', factor, start, end)

        checked(f'{name}/statistics', f'{name}/statistics', statistics)
    all_published = True
    frames: tuple[Literal['fit'], Literal['predict']] = ('fit', 'predict')
    for frame in frames:
        for key in keys:
            if not checked(f'block_{frame}/{key}', 'datablocks', lambda rev: rebuild_block(
                    job, rev, cast(Literal['fit', 'predict'], frame), key,
                    repair_bounds=(start, end) if tracked else None)):
                all_published = False
    if not all_published:
        return False
    confirm_stage_group(job.guard, 'datablocks')
    factors = [factor.factor_name for group in groups.values() for factor in group]
    checked('production_review', 'production_review', lambda rev: job.mark(rev, 'complete_v2', _review_production(factors)))
    return True
