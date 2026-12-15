"""Run the protected source-to-model-input rollback workflow."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from src.automation.scheduling import rollback_control
from src.automation.scheduling.rollback_control import RollbackWindow
from src.data import DATAVENDOR
from src.data.containers.data_block import DataBlock, FREQUENT_DBS, raw_sources_only
from src.proj import CALENDAR, DB, Dates, Logger, MACHINE, PATH
from src.proj.db.interface.db_path import DBPath
from src.proj.db.io.mmap import ArrayMemoryMap
from src.proj.util.functional.parallel import serial_execution
from src.res.factor.calculator import PoolingFactorUpdater, StockFactorUpdater
from src.shared.file_ops import fsync_dir

from .rollback_affiliated import affiliated_stages
from .rollback_annual import annual_portfolio_stage
from .rollback_export import factor_export_stage
from .rollback_labels import label_stage
from .rollback_listing import listing_price_stage
from .rollback_market import market_factor_stage
from .rollback_pooling import pooling_factor_stage
from .rollback_preprocess import preprocess_stages
from .rollback_quotes import quote_stage
from .rollback_risk import risk_model_stage
from .rollback_sources import FrozenSources, read_sources, tushare_backup_stage
from .rollback_stats import factor_stats_stage
from .rollback_stock import stock_factor_stage
from .rollback_transaction import RollbackStage, execute_rollback

__all__ = ['rollback_update']


def _rollback_window(last_trusted: int, pending: RollbackWindow | None) -> RollbackWindow | None:
    try:
        if type(last_trusted) is not int or not 19000101 <= last_trusted <= 99991231:
            raise ValueError
        datetime.strptime(str(last_trusted), '%Y%m%d')
    except ValueError:
        raise ValueError('The last trusted trading day must be a valid YYYYMMDD date.') from None
    if pending is not None:
        if pending.trusted != last_trusted:
            raise ValueError(f'An unfinished rollback is waiting for trusted trading day {pending.trusted}')
        return pending
    if int(CALENDAR.td(last_trusted)) != last_trusted:
        raise ValueError(f'{last_trusted} is not a trading day.')
    cutoff = int(CALENDAR.td(CALENDAR.update_to(key='tushare')))
    updated = CALENDAR.updated()
    if last_trusted > cutoff:
        raise ValueError('The last trusted trading day is after the available update cutoff.')
    if last_trusted > updated:
        raise ValueError(f'The trusted day {last_trusted} is missing from the current trading data.')
    if last_trusted < (earliest := int(CALENDAR.td(updated, -10))):
        raise ValueError(f'The trusted day {last_trusted} precedes the ten-session limit ({earliest}).')
    if last_trusted == cutoff:
        return None
    start = int(CALENDAR.td(last_trusted, 1))
    return RollbackWindow(last_trusted, start, cutoff, int(CALENDAR.td(start, -21)))


def _remove_raw_caches() -> RollbackStage:
    paths: list[Path] = []
    bundles: list[Path] = []
    for name in FREQUENT_DBS:
        source, key = name.split('.')
        path = DataBlock.path_raw(source, key, find_if_not_exists=False)
        bundles.append(path)
        mmap = ArrayMemoryMap(path)
        paths.extend((mmap.data_path, mmap.meta_path, path / 'index.pt',
                      path.with_suffix('.pt'), path.with_suffix('.feather')))

    def write() -> None:
        for path in paths:
            path.unlink(missing_ok=True)
        for bundle in bundles:
            for path in (bundle / 'values', bundle):
                if path.is_dir():
                    path.rmdir()
        for bundle in bundles:
            if bundle.parent.is_dir():
                fsync_dir(bundle.parent)

    def verify() -> None:
        if any(path.exists() for path in (*paths, *bundles)):
            raise ValueError('A raw DataBlock cache still contains the superseded revision')

    files = tuple(paths)
    return RollbackStage('raw-cache-invalidation', files, write, verify, removals=files)


def _ordered(stages: Sequence[RollbackStage]) -> tuple[RollbackStage, ...]:
    """Route reads of replaced inputs to their preceding verified output."""
    prior: set[Path] = set()
    ordered = []
    for stage in stages:
        inputs = set(stage.inputs)
        ordered.append(replace(stage, inputs=tuple(sorted(inputs - prior)),
                               requires=tuple(sorted(set(stage.requires) | (inputs & prior)))))
        prior.update(stage.outputs)
    return tuple(ordered)


def _stages(window: RollbackWindow, frozen: FrozenSources) -> tuple[tuple[RollbackStage, ...], tuple[Path, ...]]:
    source = frozen.stage()
    quotes = quote_stage(window, frozen.quotes())
    fallbacks = tushare_backup_stage(window)
    stages = [source, quotes, fallbacks, listing_price_stage(window), risk_model_stage(window, ()), label_stage(window)]
    stages.extend(affiliated_stages(window, (*source.outputs, *quotes.outputs)))
    if (market := market_factor_stage(window, rebuilt_sources=source.outputs)) is not None:
        stages.append(market)
    stock_calculators = StockFactorUpdater.calculators()
    intraday_dates = {
        int(date) for calc in stock_calculators if calc.category0 == 'high_frequency'
        for date in calc.target_dates(window.source_start, window.cutoff, overwrite=True)
    }
    projected = frozenset(source.outputs)
    missing_minutes = [(date, key) for date in sorted(intraday_dates) for key in ('min', '5min')
                       if not DB.path('trade', key, date, use_alt=True).is_file()
                       and DB.path('trade', key, date) not in projected]
    if missing_minutes:
        raise FileNotFoundError(f'Stock factor rollback needs the frozen minute inputs: {missing_minutes}')
    if (stocks := stock_factor_stage(window)) is not None:
        stages.append(stocks)
    verified_inputs = tuple(output for stage in stages for output in stage.outputs)
    if (pool := pooling_factor_stage(window, verified_inputs=verified_inputs, immutable_inputs=())) is not None:
        stages.append(pool)
    calculators = (*stock_calculators, *PoolingFactorUpdater.calculators())
    planned = {calc.factor_name: Dates(calc.target_dates(window.source_start, window.cutoff, overwrite=True))
               for calc in calculators}
    if (stats := factor_stats_stage(window, planned)) is not None:
        stages.append(stats)
    export = factor_export_stage()
    stages.append(export)
    if (annual_inputs := annual_portfolio_stage(window, frozen.fingerprint)) is not None:
        stages.append(annual_inputs)
    rebuilt = tuple(output for stage in stages for output in stage.outputs)
    stages.extend(preprocess_stages(window, rebuilt_outputs=rebuilt))
    stages.append(_remove_raw_caches())
    external = tuple(path for path in (*export.outputs, *fallbacks.outputs) if not path.is_relative_to(PATH.data))
    return _ordered(stages), external


def rollback_update(rollback_date: int, *, source_bundle: str | None = None) -> None:
    """Restore corrected raw observations and verify every downstream publication."""
    if not MACHINE.updatable:
        raise RuntimeError(f'{MACHINE.name} is not an updatable rollback host')
    directory = rollback_control.state_dir()
    pending = rollback_control.request(directory)
    window = _rollback_window(rollback_date, pending.window if pending is not None else None)
    if window is None:
        Logger.conclude(f'No trading sessions to rebuild after {rollback_date}.')
        return
    if DBPath('trade', 'day').max_date(cache=False) > window.cutoff:
        message = 'Rollback cutoff precedes published daily data'
        if pending is not None:
            # A drain may have failed before the first locked preflight.
            from .rollback_transaction import recover_unwritten_preflight
            recover_unwritten_preflight(directory, pending, message)
        raise ValueError(message)
    bundle = Path(source_bundle) if source_bundle else PATH.updater / 'rollback' / str(rollback_date)
    if not (bundle / 'manifest.json').is_file():
        raise ValueError(f'Frozen rollback source manifest is missing at {bundle}. No data was changed.')
    with raw_sources_only(), serial_execution():
        frozen = read_sources(bundle, window)
        stages, external_outputs = _stages(window, frozen)

        def verify_plan() -> None:
            frozen.verify_listing_scope()
            current, external = _stages(window, frozen)
            if external != external_outputs or current != stages:
                raise ValueError('The rollback inventory changed while waiting for active work to drain')
            if DBPath('trade', 'day').max_date(cache=False) > window.cutoff:
                raise ValueError('Rollback cutoff precedes published daily data')

        def verify() -> None:
            if DBPath('trade', 'day').max_date(cache=False) != window.cutoff:
                raise ValueError('Published source dates do not match the frozen rollback cutoff')
            DATAVENDOR.clear_all()

        execute_rollback(directory=directory, root=PATH.data, window=window, stages=stages,
                         external_outputs=external_outputs, verify=verify, verify_plan=verify_plan)
    Logger.conclude(f'Rebuilt and verified data after trusted session {window.trusted} through {window.cutoff}.')
