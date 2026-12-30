"""Build and validate annual market and membership tables without constructing portfolios."""
from __future__ import annotations

import json
import os
import shutil
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd

from src.data import DATAVENDOR
from src.proj import CALENDAR, DB, Load, Logger
from src.proj.db.io.dataframe import dfIOHandler
from src.res.universe.universe import UniverseExclusions
from . import annual_store as store

__all__ = ['available_dates', 'build_market', 'build_membership', 'rebuild', 'refresh_daily', 'verify']


def available_dates() -> list[int]:
    return [int(d) for d in DB.dates('trade', 'day') if int(d) >= store.FIRST_DATE]


def build_market(dates: list[int]) -> pd.DataFrame:
    frames = []
    for date, industries in DATAVENDOR.INFO.iter_daily_industry(dates):
        industry = industries['indus'].rename('industry')
        end = int(DATAVENDOR.td(date, 1))
        returns = [
            DATAVENDOR.get_quote_ret(date, end, 'close', price, portfolio=True)['ret'].rename(f'return_{price}')
            for price in store.PRICES
        ]
        # Portfolio quotes already exclude absent endpoints and nonfinite returns.
        # An NA in a return column represents a security absent from that quote.
        frame = pd.concat([industry, *returns], axis=1).rename_axis('secid').reset_index()
        frames.append(frame.assign(date=date))
    panel = pd.concat(frames, ignore_index=True)
    panel['industry'] = panel.industry.astype('category')
    return panel.sort_values(['date', 'secid'], ignore_index=True)


def build_membership(dates: list[int]) -> pd.DataFrame:
    frames = []
    for date in dates:
        path = DB.path('universe', 'top-1000', date)
        if path.is_file():
            frames.append(Load.df(path).assign(date=date))
    if not frames:
        return pd.DataFrame(columns=['date', 'secid'])
    UniverseExclusions.prepare_warnst(
        [int(frame.date.iloc[0]) for frame in frames if not frame.empty and 'warnst' not in frame]
    )
    for frame in frames:
        if not frame.empty:
            UniverseExclusions.append_exclusions(frame, int(frame.date.iloc[0]), write_cache=False)
    return pd.concat(frames, ignore_index=True).sort_values(['date', 'secid'], ignore_index=True)


def rebuild(years: Iterable[int] | None = None, *, daily: bool = False) -> list[int]:
    """Replace complete selected years. A full rebuild discards superseded coverage."""
    all_dates: dict[int, list[int]] = defaultdict(list)
    for date in available_dates():
        all_dates[date // 10000].append(date)
    if not all_dates:
        return []

    root = store.cache_root()
    root.mkdir(parents=True, exist_ok=True)
    with store.writer(root) as lock_publication:
        try:
            prior, old = store.current(root)
        except (OSError, ValueError):
            prior, old = None, None

        selected = set(all_dates) if years is None else set(years)
        if daily:
            latest = max(all_dates)
            oldest = latest
            if old and old['years']:
                oldest = min(latest, max(map(int, old['years'])))
            previous = int(CALENDAR.td(all_dates[latest][-1], -1)) // 10000
            selected = {year for year in all_dates if year >= min(oldest, previous)}
        unknown = selected - all_dates.keys()
        if unknown:
            raise ValueError(f'No daily portfolio data for years {sorted(unknown)}')

        DATAVENDOR.INFO.clear_all()
        DATAVENDOR.TRADE.clear_all()
        folder = Path(mkdtemp(prefix='generation-', dir=root))
        pointer = folder / 'pointer'
        manifest: store.Manifest = {'schema': store.SCHEMA, 'years': {}}
        try:
            if prior is not None and old is not None and (daily or years is not None):
                for year, dates in old['years'].items():
                    year_number = int(year)
                    if year_number not in all_dates or year_number in selected:
                        continue
                    if daily and dates[-1] > all_dates[year_number][-1]:
                        continue
                    if not all((prior / f'{year}-{kind}.feather').is_file() for kind in store.KINDS):
                        continue
                    for kind in store.KINDS:
                        filename = f'{year}-{kind}.feather'
                        os.link(prior / filename, folder / filename)
                    manifest['years'][year] = dates
            for index, year in enumerate(sorted(selected), 1):
                dates = all_dates[year]
                Logger.info(f'Annual portfolio inputs {index}/{len(selected)}: {year}, {len(dates)} dates')
                for kind, make in (('market', build_market), ('membership', build_membership)):
                    Logger.info(f'Preparing annual {kind} inputs for {year}')
                    frame = make(dates)
                    store.validate(kind, frame, dates)
                    path = folder / f'{year}-{kind}.feather'
                    dfIOHandler.save_df(frame, path, compression='lz4')
                    store.validate(kind, pd.read_feather(path), dates)
                manifest['years'][str(year)] = dates
            (folder / 'manifest.json').write_text(json.dumps(manifest))
            pointer.write_text(folder.name)
            lock_publication()
            os.replace(pointer, root / 'current')
        except BaseException:
            if pointer.exists() or not (folder / 'manifest.json').is_file():
                shutil.rmtree(folder)
            raise
        # Readers already hold open handles to their generation, including across publication.
        for stale in root.glob('generation-*'):
            if stale != folder:
                try:
                    shutil.rmtree(stale)
                except OSError as error:
                    Logger.warning(f'Annual portfolio input cleanup deferred: {error}')
    return sorted(selected)


def refresh_daily() -> None:
    """Publish the current year's inputs after the daily data refresh."""
    with Logger.Paragraph('Annual Portfolio Inputs', 3):
        try:
            rebuild(daily=True)
        except Exception as error:
            Logger.error(f'Annual portfolio input refresh failed: {error}')


def verify() -> bool:
    """Verify every expected partition for the one-time version patch."""
    expected: dict[str, list[int]] = defaultdict(list)
    for date in available_dates():
        expected[str(date // 10000)].append(date)
    if not expected:
        return True
    with store.snapshot(store.cache_root()) as (folder, manifest):
        if manifest['years'] != expected:
            return False
        for i, (year, dates) in enumerate(expected.items(), 1):
            Logger.info(f'Verifying annual portfolio inputs {i}/{len(expected)}: {year}')
            for kind in store.KINDS:
                store.validate(kind, pd.read_feather(folder / f'{year}-{kind}.feather'), dates)
    return True
