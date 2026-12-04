"""Replay minute consumers in dependency order after the source revision is published."""
from __future__ import annotations

__all__ = [
    'RESUME_REVISION',
    'rebuild_minute_consumers',
]

from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from functools import partial
from itertools import batched, groupby
from time import perf_counter

import pandas as pd

from src.automation.nightly_maintenance import log_date_plan
from src.data.preprocess.nightly_rebuild import rebuild_block, retire_60m
from src.proj import CALENDAR, DB, Logger
from src.proj.db.basic import dfHandler
from src.proj.db.interface.db_path import DBPath
from src.proj.db.io.output_lock import output_lock

from .sec_none_migration import MINUTE_DATABLOCKS

# The 181 stock dates were republished to repair receipts for the same input data.
RESUME_REVISION = 'minute_consumers_v1_a15085f58a41f51a'

HF_KEYS = ('hf_correlation', 'hf_liquidity', 'hf_momentum', 'hf_volatility')


def _save_frame(job, frame, src, key, date=None):
    if frame.empty:
        raise ValueError(f'{src}/{key} produced no rows for {date}')
    descriptor = DBPath(src, key)
    job.write_frame(dfHandler.reset_index_pandas(frame), descriptor.path_exact(date))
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


def _tables(job, stage, start, end):
    from src.data.update.custom.daily_risk import DailyRiskUpdater as DailyRisk, calc_daily_risk
    from src.data.update.custom.market_daily_risk import MarketDailyRiskUpdater as MarketRisk

    source_dates = DB.dates('trade', '5min', use_alt=True)
    daily = [int(day) for day in source_dates.slice(start=max(start, DailyRisk.START_DATE), end=end)
             if not (job.read(stage, f'exposure/daily_risk/{day}') and
                     DB.path(DailyRisk.DB_SRC, DailyRisk.DB_KEY, day).is_file())]
    market_frame = DB.load(MarketRisk.DB_SRC, MarketRisk.DB_KEY, vb_level='never')
    market_present = set() if market_frame.empty else set(dfHandler.reset_index_pandas(market_frame)['date'])
    market = [int(day) for day in source_dates.slice(start=max(start, MarketRisk.START_DATE), end=end)
              if not (job.read(stage, f'market_daily/risk/{day}') and day in market_present)]
    log_date_plan('Nightly risk plan', {'exposure/daily_risk': daily, 'market_daily/risk': market})

    for month, days in groupby(daily, key=lambda day: day // 100):
        with _month_progress('exposure/daily_risk', month) as counts:
            for day in days:
                job.guard()
                _save_daily(job, calc_daily_risk(day), DailyRisk.DB_SRC, DailyRisk.DB_KEY, day)
                job.mark(stage, f'exposure/daily_risk/{day}')
                counts['written'] += 1
    for month, days in groupby(market, key=lambda day: day // 100):
        with _month_progress('market_daily/risk', month) as counts:
            for dates in batched(days, 10):
                job.guard()
                data = pd.concat([MarketRisk.calculate(day, backend='polars') for day in dates])
                if set(data['date']) != set(dates):
                    raise ValueError(f'Market risk did not cover all required dates {dates}')
                MarketRisk.append_result(data, save=partial(_save_frame, job))
                for day in dates:
                    job.mark(stage, f'market_daily/risk/{day}')
                counts['written'] += len(dates)


def _factor_value_plan(job, stage, label, factors, start, end):
    pending_by_day = defaultdict(list)
    reused = Counter()
    dates_by_name = {}
    for factor in factors:
        job.guard()
        name = factor.factor_name
        dates_by_name[name] = pending_dates = []
        for day in map(int, factor.target_dates(start=start, end=end, overwrite=True)):
            item = f'{name}/{day}'
            if job.read(stage, item) and DB.path(factor.db_src, factor.db_key, day).is_file():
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
                                    job.guard()
                                    data = factor.validate_value(factor(day), day, strict=True)
                                    _save_daily(job, data, factor.db_src, factor.db_key, day)
                                    job.mark(stage, f'{factor.factor_name}/{day}')
                                    counts['written'] += 1
                    DATAVENDOR.data_storage_control()
    finally:
        DATAVENDOR.MKLINE.clear_all()


def _factor_stats(job, stage, factor, start, end):
    name = factor.factor_name
    stored = factor.stats_stored_dates()
    for period, dates in factor.stats_target_dates(start, end, overwrite=True).items():
        present = set(stored[period])
        # Preserve the existing 40-date keys. A receipt alone cannot restore a missing stats file.
        batches = batched(map(int, dates), 40)
        for month, month_batches in groupby(batches, key=lambda batch: batch[-1] // 100):
            with _month_progress(f'{name} {period} stats', month) as counts:
                for batch in month_batches:
                    job.guard()
                    item = f'{name}/{period}/{batch[0]}-{batch[-1]}'
                    if job.read(stage, item) and present.issuperset(batch):
                        counts['reused'] += len(batch)
                        continue
                    factor.update_periodic_stats(period, list(batch), overwrite=True,
                                                 save=partial(_save_frame, job), log_success=False, require_complete=True)
                    job.mark(stage, item)
                    counts['written'] += len(batch)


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
    end = max(previous_end, int(CALENDAR.updated()))
    Logger.info(f'Nightly minute downstream plan | {revision} | {start}–{end} '
                f'(previous target {previous_end}) | risk tables, minute correlations and stats, '
                'minute factors and stats, UMR and stats, then DataBlocks', vb_level=0)
    keys = (*MINUTE_DATABLOCKS, 'market', 'minc', 'mincr', *HF_KEYS, 'momentum')
    Logger.info(f'Nightly minute DataBlock targets | fit and predict | {", ".join(keys)}', vb_level=0)

    stage = f'{revision}_factors'
    groups = _factor_groups()
    if not any(groups.values()):
        raise RuntimeError('Nightly factor registry contains no minute-derived factors')
    plans = {label: _factor_value_plan(job, stage, label, factors, start, end)
             for label, factors in groups.items() if factors}

    if end > previous_end:
        job.mark(revision, 'bounds', [start, end])
    _tables(job, f'{revision}_tables', start, end)
    retire_60m(job, revision)
    for label, plan in plans.items():
        _factor_values(job, stage, label, plan)
        Logger.info(f'Nightly {label} statistics | checking daily and weekly targets for {start}–{end}', vb_level=0)
        for factor in groups[label]:
            _factor_stats(job, stage, factor, start, end)
    all_published = True
    for frame in ('fit', 'predict'):
        for key in keys:
            job.guard()
            if not rebuild_block(job, revision, frame, key):
                all_published = False
    if not all_published:
        return False
    factors = [factor.factor_name for group in groups.values() for factor in group]
    job.mark(revision, 'complete_v2', _review_production(factors))
    return True
