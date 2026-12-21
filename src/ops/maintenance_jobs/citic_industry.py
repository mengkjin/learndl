"""Fill missing CITIC index quotes and publish publication-aware market event history."""
from __future__ import annotations

__all__ = ['run', 'build_market_block']

import hashlib
import json
import os
import sqlite3
from contextlib import closing
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.ops.maintenance_stages import namespace, progress, rebuild_data_block, stage
from src.ops.nightly_factor_repair import Repair
from src.ops.nightly_maintenance import disk_reserve_gib
from src.data.download.tushare.task.t04_index import ZXIndexDaily
from src.data.preprocess.factor_sequence.bundle import file_digest, write_json
from src.data.preprocess.factor_sequence.context_audit import event_channels
from src.data.preprocess.factor_sequence.numeric import pack
from src.data.preprocess.factor_sequence.repaired_bundle import load_repaired_manifest
from src.data.preprocess.factor_sequence.schema import EVENTS
from src.data.util import DataBlock
from src.proj import CALENDAR, DB, Load, Logger, MACHINE, PATH
from src.proj.db.io.output_lock import output_lock
from src.res.factor.defs.market.level0.market.event import high_level_switch, platform_breakout, selloff_rebound

REVISION = 'citic_daily_launch_v1'
EVENT = 'high_level_switch'
SOURCE = 'repaired_20261117'
TEST_START, TEST_END = 20170103, 20260723


def _fill(old, fresh, key):
    """Only append absent keys and fill null cells on matching keys."""
    fresh = fresh.copy()
    if not old.empty:
        # Older day partitions store trade_date as text. Index histories may
        # also contain a legacy date alias. Preserve their existing schema.
        sample = old['trade_date'].dropna()
        if len(sample) and isinstance(sample.iloc[0], str):
            fresh['trade_date'] = fresh.trade_date.astype(str)
        if 'date' in old and 'date' not in fresh:
            fresh['date'] = pd.to_numeric(fresh.trade_date)
    fresh = fresh.set_index(key, verify_integrity=True)
    if fresh.index.hasnans or fresh.close.isna().any():
        raise ValueError(f'Invalid live quote: {key}')
    if old.empty:
        return fresh.reset_index()
    stored = old.set_index(key, verify_integrity=True)
    if stored.index.hasnans:
        raise ValueError(f'Missing stored quote key: {key}')
    # The repair inventory is missing closes. A complete bar can have
    # legitimately absent volume/OHLC fields in its historical schema.
    common = stored.index[stored.close.isna()].intersection(fresh.index)
    extra = fresh.loc[~fresh.index.isin(stored.index)].reindex(columns=stored.columns)
    if not len(common) and extra.empty:
        return None
    result = stored.copy()
    for col in stored.columns.intersection(fresh.columns):
        holes = common[stored.loc[common, col].isna() & fresh.loc[common, col].notna()]
        if len(holes):
            result.loc[holes, col] = fresh.loc[holes, col]
    if not extra.empty:
        result = pd.concat([result, extra])
    return result.sort_index().reset_index()[old.columns]


def _quotes(ledger, manifest, folder, **_):
    dates = pd.Index(manifest['dates'])
    fetcher = ZXIndexDaily()
    folder.mkdir(exist_ok=True)
    for i, code in enumerate(manifest['codes']):
        ledger.guard(stage='quotes', item=code)
        path = folder / f'{code}.feather'
        receipt = ledger.read('quotes', code)
        if receipt and path.is_file() and file_digest(path) == receipt:
            continue
        parts = []
        for start in range(0, len(dates), 1500):
            window = dates[start:start + 1500]
            ledger.guard(stage='quotes', item=f'{code}/{window[0]}')
            frame = fetcher.iterate_fetch(fetcher.api.ci_daily, limit=2000, ts_code=code,
                                          start_date=str(window[0]), end_date=str(window[-1]))
            if not frame.empty:
                frame = frame.astype({'trade_date': int})
                if not frame.trade_date.isin(window).all() or not frame.ts_code.eq(code).all():
                    raise ValueError(f'Unexpected ci_daily response for {code}')
                parts.append(frame)
        quotes = pd.concat(parts, ignore_index=True).sort_values('trade_date').reset_index(drop=True)
        existing = Load.df(DB.path('index_daily', code), key_column=None)
        first = min(quotes.trade_date.min(), pd.to_numeric(existing.trade_date).min()) if not existing.empty else quotes.trade_date.min()
        expected = dates[dates >= first]
        if (not np.array_equal(quotes.trade_date, expected)
                or not np.isfinite(quotes.close).all() or not quotes.close.gt(0).all()):
            raise ValueError(f'Incomplete live ci_daily history for {code}')
        tmp = path.with_suffix('.tmp')
        quotes.to_feather(tmp)
        tmp.replace(path)
        ledger.mark('quotes', code, file_digest(path))
        progress(ledger.guard, i + 1, f'{i + 1} industry histories verified')


def _publish_missing(ledger, src, key, date, frame, index):
    path = DB.path(src, key, date)
    with output_lock(path):
        old = Load.df(path, key_column=None) if path.is_file() else pd.DataFrame()
        updated = _fill(old, frame, index)
        if updated is not None:
            ledger.publish(updated, src, key, date, guard=False)


def _prices(ledger, manifest, folder, **_):
    quote_ledger = Repair(ledger.db, ledger.guard, ledger.reserve,
                          revision=namespace(ledger.guard, 'quotes', REVISION), scoped=True)
    frames = []
    for code in manifest['codes']:
        ledger.guard(stage='prices', item=code)
        path = folder / f'{code}.feather'
        if file_digest(path) != quote_ledger.read('quotes', code):
            raise ValueError(f'Quote receipt mismatch for {code}')
        frame = pd.read_feather(path)
        frames.append(frame)
        if not ledger.read('prices', code):
            _publish_missing(ledger, 'index_daily', code, None, frame, 'trade_date')
            ledger.mark('prices', code)
    receipts = ledger.receipts('days')
    for i, (d, frame) in enumerate(pd.concat(frames).groupby('trade_date', sort=True)):
        day = int(d)
        if str(day) in receipts:
            continue
        ledger.guard(stage='prices', item=str(day))
        if not DB.path('trade', 'zx_industry_index', day).is_file():
            # A new daily partition must include all levels for normal consumers.
            full = ZXIndexDaily().get_data(day)
            if full.empty or not full.trade_date.eq(day).all() or not set(frame.ts_code) <= set(full.ts_code):
                raise ValueError(f'Incomplete new daily partition: {day}')
            frame = full
        _publish_missing(ledger, 'trade', 'zx_industry_index', day, frame, 'ts_code')
        ledger.mark('days', str(day))
        progress(ledger.guard, i + 1, f'{i + 1} daily files verified')


def _verify(flags):
    test = flags.loc[TEST_START:TEST_END]
    dates = CALENDAR.range(TEST_START, TEST_END, 'td')
    if (not np.array_equal(test.index, dates) or len(test) != 2319 or not test.isin([0, 1]).all()
            or test.sum() != 14):
        raise ValueError(f'{EVENT}: {test.notna().sum()} valid days, {test.sum()} triggers; expected 2319/14')
    return [int(d) for d in test.index[test.eq(1)]]


def _event(ledger, manifest, **_):
    calc = high_level_switch()
    end = manifest['dates'][-1]
    ledger.guard(stage='event', item=EVENT)
    new = calc.validate_value(calc.calc_history(end), end)
    triggers = _verify(new.set_index('date')[EVENT])
    src, key = calc.db_src, calc.db_key
    with output_lock(DB.path(src, key)):
        old = DB.load(src, key)
        tail = old.loc[~old.date.between(new.date.min(), end)] if not old.empty else old
        ledger.publish(pd.concat([new, tail], ignore_index=True), src, key, guard=False)
        actual = _verify(DB.load(src, key).set_index('date')[EVENT])
        if triggers != actual:
            raise ValueError('Published event history differs')
    return {'valid': 2319, 'triggers': actual}


def _market(ledger, manifest, **_):
    parent = Path(manifest['parent'])
    meta = load_repaired_manifest(parent, verify=False)
    dates = np.load(parent / 'dates.npy')
    names = meta['blocks']['factormarket']['features']
    old_path = parent / 'factormarket.npy'
    if file_digest(old_path) != meta['files']['factormarket.npy']:
        raise ValueError('Parent factormarket checksum mismatch')
    market = np.load(old_path)
    calc = high_level_switch()
    flag = DB.load(calc.db_src, calc.db_key).set_index('date')[EVENT].sort_index()
    history = flag.reindex(CALENDAR.range(int(flag.index.min()), int(dates[-1]), 'td'))
    flags, ages = event_channels(history)
    encoded, channels = pack({EVENT: flags.reindex(dates).to_numpy(),
                              EVENT + '__age': pd.Series(ages, index=history.index).reindex(dates).to_numpy()})
    for i, channel in enumerate(channels):
        market[0, :, 0, names.index(channel)] = encoded[:, i]
    def check(array):
        flags = pd.Series(array[0, :, 0, names.index(EVENT)], index=dates)
        valid = array[0, :, 0, names.index(EVENT + '__valid')] == 1
        return _verify(flags.where(valid))
    triggers = check(market)
    if triggers != _verify(flag):
        raise ValueError('Event and factormarket trigger dates differ')
    with TemporaryDirectory(dir=parent.parent) as temp:
        staged = Path(temp) / 'bundle'
        staged.mkdir()
        np.save(staged / 'factormarket.npy', market)
        digest = file_digest(staged / 'factormarket.npy')
        identity = {'parent': meta['version'], 'revision': REVISION, 'factormarket': digest}
        version = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
        target = parent.parent / version
        expected = meta | {'version': version, 'market_repair': identity,
                           'files': meta['files'] | {'factormarket.npy': digest}}
        if not target.exists():
            for filename in meta['files']:
                if filename != 'factormarket.npy':
                    os.link(parent / filename, staged / filename)
            write_json(staged / 'manifest.json', expected)
            load_repaired_manifest(staged)
            staged.rename(target)
        elif load_repaired_manifest(target) != expected:
            raise ValueError('Published factormarket manifest differs')
    if check(np.load(target / 'factormarket.npy')) != triggers:
        raise ValueError('Published factormarket failed verification')
    return {'dataset': str(target), 'valid': 2319, 'triggers': triggers}


def run(guard, _slot: float) -> tuple[str, str]:
    """Resume the frozen quote repair, then publish the event and derived immutable bundle."""
    root = PATH.local / MACHINE.name / REVISION
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / 'progress.sqlite')) as db:
        reserve = disk_reserve_gib() * (1 << 30)
        base = Repair(db, guard, reserve, revision=REVISION)
        manifest = base.read('run', 'scope')
        if not manifest:
            parent = json.loads((PATH.lc_share / 'factor_sequence' / f'{SOURCE}.json').read_text())
            benchmark = DB.load('index_daily', '000985.CSI')
            dates = CALENDAR.range(int(benchmark.trade_date.min()), int(benchmark.trade_date.max()), 'td')
            codes = sorted(DB.load('information', 'zx_industry').l1_code.dropna().unique())
            if not codes or not len(dates):
                raise ValueError('Missing historical repair scope')
            manifest = {'parent': parent['dataset'], 'dates': list(map(int, dates)), 'codes': codes}
            base.mark('run', 'scope', manifest)
        folder = root / namespace(guard, 'quotes', REVISION) / 'quotes'
        folder.parent.mkdir(parents=True, exist_ok=True)
        for name, action in [('quotes', _quotes), ('prices', _prices), ('event', _event), ('factormarket', _market)]:
            revision = namespace(guard, name, REVISION)
            ledger = Repair(db, guard, reserve, revision=revision, scoped=True)
            def execute():
                result = action(ledger=ledger, manifest=manifest, folder=folder)
                ledger.mark(name, 'complete', result or True)
                return True
            if not stage(guard, name, name, REVISION, partial(ledger.read, name, 'complete'), execute):
                return 'waiting on data', name
        detail = json.dumps(ledger.read('factormarket', 'complete'))
        Logger.stdout(detail)
        return 'complete', detail


MARKET_BLOCK_REVISION = 'factorseq_market_daily_v1'
MARKET_BLOCK_START = 20110101


def _verify_market_history(stored: pd.DataFrame, calculated: pd.DataFrame) -> None:
    """Verify the dates and validity the standard market processor will actually read."""
    flags = stored.set_index('date')
    effective = flags[EVENT]
    if 'source_valid' in flags:
        effective = effective.where(flags.source_valid.eq(1))
    if _verify(effective) != _verify(calculated.set_index('date')[EVENT]):
        raise ValueError(f'{EVENT}: stored trigger dates differ from recalculated history')


def _backfill_event_days(ledger: Repair, end: int) -> bool:
    days = CALENDAR.range(MARKET_BLOCK_START, end, 'td')
    for index, event_type in enumerate((selloff_rebound, platform_breakout, high_level_switch), 1):
        name = event_type.factor_name
        ledger.guard(stage='events', item=name)
        if ledger.read('events', name):
            continue
        calc = event_type()
        fresh = calc.validate_value(calc.calc_history(end), end)
        new = fresh.loc[fresh.date.isin(days)]
        if new.date.duplicated().any() or not np.array_equal(new.date.to_numpy(), days):
            raise ValueError(f'{name}: event source does not cover the requested trading calendar')
        with output_lock(calc.target_path()):
            old = DB.load(calc.db_src, calc.db_key, vb_level='never')
            if not old.empty and old.date.duplicated().any():
                raise ValueError(f'{name}: duplicate stored event dates')
            missing = new if old.empty else new.loc[~new.date.isin(old.date)]
            result = pd.concat([old, missing], ignore_index=True).sort_values('date').reset_index(drop=True)
            if name == EVENT:
                _verify_market_history(result, new)
            if not missing.empty:
                ledger.publish(result, calc.db_src, calc.db_key, guard=False)
        ledger.mark('events', name, {'added': len(missing), 'through': end})
        progress(ledger.guard, index, f'{name}: {len(missing)} missing dates published through {end}')
    ledger.mark('events', 'complete', {'through': end})
    return True


def build_market_block(guard, _slot: float) -> tuple[str, str]:
    """Backfill the events and build standard fit and predict DataBlocks."""
    root = PATH.local / MACHINE.name / MARKET_BLOCK_REVISION
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / 'progress.sqlite')) as db:
        reserve = disk_reserve_gib() * (1 << 30)
        base = Repair(db, guard, reserve, revision=MARKET_BLOCK_REVISION)
        scope = base.read('run', 'scope')
        if scope is None:
            end = int(CALENDAR.updated())
            if end < MARKET_BLOCK_START:
                return 'waiting on data', 'No daily stock trading data available for the market block'
            quote = DB.load('index_daily', '000985.CSI', vb_level='never')
            if quote.empty or pd.to_numeric(quote.trade_date).max() < end:
                return 'waiting on data', f'Benchmark missing through {end}'
            scope = {'end': end}
            base.mark('run', 'scope', scope)
        event_ledger = Repair(db, guard, reserve, revision=namespace(guard, 'events', MARKET_BLOCK_REVISION),
                              scoped=True)
        if not stage(guard, 'events', 'events', MARKET_BLOCK_REVISION,
                     partial(event_ledger.read, 'events', 'complete'),
                     partial(_backfill_event_days, event_ledger, scope['end'])):
            return 'waiting on data', 'Market event history incomplete'

        source_paths = [DB.path('market_factor', name) for name in EVENTS]
        source_paths.extend((DB.path('market_daily', 'risk'), DB.path('index_daily', '000985.CSI')))
        if missing := [str(path) for path in source_paths if not path.is_file()]:
            return 'waiting on data', f'Missing market block sources {missing}'
        stamps = {str(path): path.stat().st_mtime_ns for path in source_paths}
        for frame in ('fit', 'predict'):
            name = f'blocks/{frame}'
            revision = namespace(guard, name, MARKET_BLOCK_REVISION)
            ledger = Repair(db, guard, reserve, revision=revision, scoped=True)
            path = DataBlock.path_preprocess('factormarket', frame)
            if not stage(guard, name, name, MARKET_BLOCK_REVISION,
                         lambda: path.is_dir() and ledger.read(f'{revision}_block', f'{frame}/factormarket'),
                         partial(rebuild_data_block, ledger, revision, frame, 'factormarket',
                                 source_stamps=stamps)):
                return 'waiting on data', f'{frame} factormarket publication pending'
        return 'complete', f'Market events checked through {scope["end"]}; fit and predict factormarket published'
