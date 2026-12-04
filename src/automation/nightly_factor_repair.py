"""Resume the historical stock-factor formula repair in the nightly window."""
from __future__ import annotations

__all__ = ['factor_formula_repair']

from collections import defaultdict
from contextlib import closing
from itertools import batched
from pathlib import Path
import os
import json
import sqlite3
from uuid import uuid4

import pandas as pd
import portalocker

from src.automation.nightly_maintenance import log_date_plan
from src.data import DATAVENDOR
from src.data.download.other_source.rcquant.sec_none_migration import sync_directory, write_frame
from src.data.download.other_source.rcquant.storage import GIB, SpaceDeferred, check_space, frame_bytes
from src.data.loader.financial_data import financial_observation_cache
from src.data.preprocess.nightly_rebuild import rebuild_block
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
    valuation = (n for n in valuation_static.__all__ if n not in ('dtop', 'dtop_rank1y'))
    formulas = (
        *valuation, *valuation_dynamic.__all__, *earning_classic.__all__, *earning_sue.__all__, *earning_tsreg.__all__,
        *growth_acc.__all__, *growth_classic.__all__, *growth_long.__all__, *growth_rankdelta.__all__,
        *growth_trend.__all__, *growth_yoyzscore.__all__, *quality.__all__, *_INTRADAY, *momentum_pead.__all__,
        'outperform_sales', 'outperform_npro', 'sales_cagr1y_est', 'sales_cagr2y_est',
        'npro_cagr1y_est', 'npro_cagr2y_est', 'epg_est',
    )
    return (tuple(sorted(formulas)), *_DEPENDENTS)


class _Repair:
    def __init__(self, db: sqlite3.Connection, guard, reserve: int):
        self.db = db
        self.guard = guard
        self.reserve = reserve
        db.execute('CREATE TABLE IF NOT EXISTS checkpoints (stage TEXT, item TEXT, value TEXT,'
                   ' PRIMARY KEY (stage, item))')

    def read(self, stage, item):
        row = self.db.execute('SELECT value FROM checkpoints WHERE stage=? AND item=?', (stage, item)).fetchone()
        return json.loads(row[0]) if row else None

    def mark(self, stage, item, value: bool | list[int] | dict = True):
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO checkpoints VALUES (?,?,?)', (stage, item, json.dumps(value)))

    def check_space(self, path, write_bytes, *, operation):
        check_space(path, write_bytes, self.reserve, operation=operation)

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
                                    ('factor', f'{member}/{day}'))
                self.db.execute('DELETE FROM checkpoints WHERE stage=? AND substr(item,1,?)=?',
                                ('stats', len(member) + 1, f'{member}/'))
            for prefix in (f'fit/{factor.category1}', f'predict/{factor.category1}'):
                self.db.execute('DELETE FROM checkpoints WHERE stage=? AND (item=? OR substr(item,1,?)=?)',
                                (f'{_REVISION}_block', prefix, len(prefix) + 1, f'{prefix}/'))

    def publish(self, frame: pd.DataFrame, src: str, key: str, date: int | None = None) -> None:
        descriptor = DBPath(src, key)
        path = descriptor.path_exact(date)
        expected = dfHandler.reset_index_pandas(frame)
        self.check_space(path.parent, frame_bytes(expected), operation=f'publish {src}/{key}/{date}')
        backup = path.parent / f'.{_REVISION}_backup' / path.name
        staged = path.with_name(f'.{path.stem}.{uuid4().hex}.repair{path.suffix}')
        try:
            write_frame(expected, staged)
            pd.testing.assert_frame_equal(pd.read_feather(staged), expected, check_exact=True)
            self.guard()
            if path.exists() and not backup.exists():
                backup.parent.mkdir(parents=True, exist_ok=True)
                os.link(path, backup)
                sync_directory(backup.parent)
            os.replace(staged, path)
            sync_directory(path.parent)
            descriptor.clear_date_cache()
        finally:
            staged.unlink(missing_ok=True)


def _fingerprint(path: Path) -> list[int]:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return []
    return [stat.st_ino, stat.st_size, stat.st_mtime_ns]


def _values(repair: _Repair, group, manifest: dict[str, list[int]]) -> None:
    by_date = defaultdict(list)
    for factor in group:
        for day in manifest[factor.factor_name]:
            by_date[day].append(factor)

    written = 0
    with financial_observation_cache():
        for day, factors in sorted(by_date.items()):
            repair.guard()
            pending = []
            for factor in factors:
                key = f'{factor.factor_name}/{day}'
                path = factor.target_path(day)
                if _fingerprint(path) != repair.read('factor', key) or not path.is_file():
                    pending.append(factor)
            if not pending:
                continue
            minute_dates = set(map(int, CALENDAR.trailing(day, 20, 'td')))
            for collection in DATAVENDOR.MKLINE.pl_collections.values():
                collection.retain_dates(minute_dates)
            for factor in pending:
                repair.guard()
                path = factor.target_path(day)
                key = f'{factor.factor_name}/{day}'
                with output_lock(path):
                    if not path.is_file():
                        raise FileNotFoundError(f'Historical factor disappeared: {path}')
                    result = factor.validate_value(factor(day), day, strict=True)
                    if repair.read('factor', key):
                        repair.invalidate_derived(factor, day)
                    repair.publish(result, factor.db_src, factor.db_key, day)
                    repair.mark('factor', key, _fingerprint(path))
                    written += 1
            DATAVENDOR.data_storage_control()
    if written:
        Logger.info(f'Nightly formula repair wrote {written} factor dates through {max(by_date)}', vb_level=0)


def _stats(repair: _Repair, factors, manifest: dict[str, list[int]]) -> None:
    for factor in factors:
        name = factor.factor_name
        for period, dates in factor.stats_stored_dates().items():
            # Repair the historical statistics that already exist for revised factor days.
            target = dates.intersect(manifest[name])
            src = f'factor_stats_{period}'
            path = DB.path(src, factor.db_key)
            for batch in batched(map(int, target), 40):
                repair.guard()
                key = f'{name}/{period}/{batch[0]}-{batch[-1]}'
                if repair.read('stats', key) and path.is_file():
                    continue
                factor.update_periodic_stats(period, list(batch), overwrite=True,
                                             save=repair.publish, log_success=False, require_complete=True)
                repair.mark('stats', key)


def factor_formula_repair(guard, _slot: float, reserve_gib: int) -> tuple[str, str]:
    """Repair existing values before their statistics and published DataBlocks."""
    # Share the original lock across revisions, but replay even completed v1 manifests.
    root = PATH.local / MACHINE.name / 'stock_factor_formulas_v1'
    root.mkdir(parents=True, exist_ok=True)
    with portalocker.Lock(root / 'repair.lock', timeout=0), closing(sqlite3.connect(root / 'progress-v2.sqlite')) as db:
        repair = _Repair(db, guard, reserve_gib * GIB)
        if repair.read('run', 'complete'):
            return 'complete', f'{_REVISION} previously published, skipping'
        groups = [[FactorCalculator.get(name) for name in group] for group in _factor_groups()]
        factors = [factor for group in groups for factor in group]
        recorded_manifest = repair.read('run', 'factors')
        manifest = recorded_manifest
        if manifest is None:
            manifest = {factor.factor_name: list(map(int, factor.stored_dates())) for factor in factors}
        recorded_blocks = repair.read('run', 'blocks')
        if recorded_blocks is None:
            keys = sorted({factor.category1 for factor in factors if manifest[factor.factor_name]})
            blocks = []
            for frame in ('fit', 'predict'):
                for key in keys:
                    with DataBlock.preprocess_lock(key, frame):
                        if DataBlock.path_preprocess(key, frame).exists():
                            blocks.append([frame, key])
        else:
            blocks = recorded_blocks['targets']

        Logger.info(f'Nightly factor formula repair plan | {_REVISION} | base formulas, '
                    'dependent formulas, existing statistics, then existing DataBlocks', vb_level=0)
        for idx, group in enumerate(groups):
            label = 'base formulas' if idx == 0 else f'dependent formulas level {idx}'
            log_date_plan(f'Nightly formula repair {label}',
                          {factor.factor_name: manifest[factor.factor_name] for factor in group})
        block_names = ', '.join(f'{frame}/{key}' for frame, key in blocks)
        Logger.info(f'Nightly formula repair DataBlock targets | {block_names or "none"}', vb_level=0)

        if recorded_manifest is None:
            repair.mark('run', 'factors', manifest)
        try:
            for group in groups:
                _values(repair, group, manifest)
            _stats(repair, factors, manifest)
            if recorded_blocks is None:
                repair.mark('run', 'blocks', {'targets': blocks})
            for frame, key in blocks:
                guard()
                if not rebuild_block(repair, _REVISION, frame, key):
                    return 'waiting on data', f'{frame}/{key} is waiting for current dates'
        except SpaceDeferred as exc:
            return 'space deferred', str(exc)
        finally:
            DATAVENDOR.MKLINE.clear_all()
        count = sum(map(len, manifest.values()))
        repair.mark('run', 'complete', {'factor_dates': count})
        return 'complete', f'{count} historical factor dates verified'
