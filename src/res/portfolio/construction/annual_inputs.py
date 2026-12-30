"""Publish annual portfolio inputs and read immutable files for requested years."""

from __future__ import annotations

__all__ = [
    'AnnualPortfolioInputs', 'available_dates', 'rebuild', 'refresh_daily', 'verify', 'SCHEMA',
    'FIRST_DATE', 'PRICES', 'COLUMNS', 'KINDS', 'Manifest',
]

import fcntl
import json
import os
import shutil
from collections import defaultdict, OrderedDict
from collections.abc import Iterable
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import mkdtemp
from typing import BinaryIO, TypedDict

import numpy as np
import pandas as pd

from src.data import DATAVENDOR
from src.proj import CALENDAR, DB, Load, Logger, PATH
from src.proj.db.io.dataframe import dfIOHandler
from src.res.portfolio.construction.market_inputs import CURRENT, Quote
from src.res.portfolio.portfolio import Portfolio
from src.res.portfolio.universe import Universe
from src.res.universe import UniverseExclusions, UniverseMembers

SCHEMA = 1
FIRST_DATE = 20170103
PRICES = ('close', 'open', 'vwap')
COLUMNS = {'market': {'date', 'secid', 'industry', *(f'return_{price}' for price in PRICES)},
           'membership': {'date', 'secid'}}
KINDS = ('market', 'membership')


class Manifest(TypedDict):
    schema: int
    years: dict[str, list[int]]


def _root() -> Path:
    return PATH.interim / 'annual_portfolio_inputs'


def available_dates() -> list[int]:
    return [int(d) for d in DB.dates('trade', 'day') if int(d) >= FIRST_DATE]


def _current(root: Path) -> tuple[Path, Manifest]:
    generation = (root / 'current').read_text().strip()
    if not generation.startswith('generation-') or Path(generation).name != generation:
        raise ValueError('Invalid annual portfolio input pointer')
    folder = root / generation
    manifest = json.loads((folder / 'manifest.json').read_text())
    if not isinstance(manifest, dict) or manifest.get('schema') != SCHEMA or not isinstance(manifest.get('years'), dict):
        raise ValueError('Unsupported annual portfolio input format')
    return folder, {'schema': SCHEMA, 'years': manifest['years']}


def _market(dates: list[int]) -> pd.DataFrame:
    frames = []
    for date, industries in DATAVENDOR.INFO.iter_daily_industry(dates):
        industry = industries['indus'].rename('industry')
        end = int(DATAVENDOR.td(date, 1))
        returns = [
            DATAVENDOR.get_quote_ret(date, end, 'close', price, portfolio=True)['ret'].rename(f'return_{price}')
            for price in PRICES
        ]
        # Portfolio quotes already exclude absent endpoints and nonfinite returns.
        # An NA in a return column represents a security absent from that quote.
        frame = pd.concat([industry, *returns], axis=1).rename_axis('secid').reset_index()
        frames.append(frame.assign(date=date))
    panel = pd.concat(frames, ignore_index=True)
    panel['industry'] = panel.industry.astype('category')
    return panel.sort_values(['date', 'secid'], ignore_index=True)


def _membership(dates: list[int]) -> pd.DataFrame:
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


def _validate(kind: str, frame: pd.DataFrame, dates: list[int]) -> None:
    if (not COLUMNS[kind].issubset(frame.columns)
            or frame[['date', 'secid']].isna().any().any()
            or not frame.date.is_monotonic_increasing
            or frame.duplicated(['date', 'secid']).any()
            or not set(frame.date.unique()).issubset(dates)):
        raise ValueError(f'Invalid annual portfolio {kind} data for {dates[0] // 10000}')
    if kind == 'market' and set(frame.date.unique()) != set(dates):
        raise ValueError(f'Missing trading dates in annual market data for {dates[0] // 10000}')


def rebuild(years: Iterable[int] | None = None, *, daily: bool = False) -> list[int]:
    """Replace complete selected years. A full rebuild discards superseded coverage."""
    all_dates: dict[int, list[int]] = defaultdict(list)
    for date in available_dates():
        all_dates[date // 10000].append(date)
    if not all_dates:
        return []

    root = _root()
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'writer.lock').open('a') as writer, (root / 'publish.lock').open('a') as publication:
        fcntl.flock(writer, fcntl.LOCK_EX)
        try:
            prior, old = _current(root)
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
        manifest: Manifest = {'schema': SCHEMA, 'years': {}}
        try:
            if prior is not None and old is not None and (daily or years is not None):
                for year, dates in old['years'].items():
                    year_number = int(year)
                    if year_number not in all_dates or year_number in selected:
                        continue
                    if daily and dates[-1] > all_dates[year_number][-1]:
                        continue
                    if not all((prior / f'{year}-{kind}.feather').is_file() for kind in KINDS):
                        continue
                    for kind in KINDS:
                        filename = f'{year}-{kind}.feather'
                        os.link(prior / filename, folder / filename)
                    manifest['years'][year] = dates
            for index, year in enumerate(sorted(selected), 1):
                dates = all_dates[year]
                Logger.info(f'Annual portfolio inputs {index}/{len(selected)}: {year}, {len(dates)} dates')
                for kind, make in (('market', _market), ('membership', _membership)):
                    Logger.info(f'Preparing annual {kind} inputs for {year}')
                    frame = make(dates)
                    _validate(kind, frame, dates)
                    path = folder / f'{year}-{kind}.feather'
                    dfIOHandler.save_df(frame, path, compression='lz4')
                    _validate(kind, pd.read_feather(path), dates)
                manifest['years'][str(year)] = dates
            (folder / 'manifest.json').write_text(json.dumps(manifest))
            pointer.write_text(folder.name)
            fcntl.flock(publication, fcntl.LOCK_EX)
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
    with (_root() / 'publish.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        folder, manifest = _current(_root())
        if manifest['years'] != expected:
            return False
        for i, (year, dates) in enumerate(expected.items(), 1):
            Logger.info(f'Verifying annual portfolio inputs {i}/{len(expected)}: {year}')
            for kind in KINDS:
                _validate(kind, pd.read_feather(folder / f'{year}-{kind}.feather'), dates)
    return True


class AnnualPortfolioInputs:
    """One read-only view of the requested annual files for a portfolio evaluation."""

    def __init__(self, dates: Iterable[int], stack: ExitStack):
        self.files: dict[tuple[str, int], BinaryIO] = {}
        self.frames: OrderedDict[tuple[str, int], pd.DataFrame] = OrderedDict()
        root = _root()
        try:
            with (root / 'publish.lock').open('rb') as lock:
                fcntl.flock(lock, fcntl.LOCK_SH)
                folder, manifest = _current(root)
                for year in {int(d) // 10000 for d in dates}.intersection(map(int, manifest['years'])):
                    for kind in KINDS:
                        try:
                            self.files[kind, year] = stack.enter_context((folder / f'{year}-{kind}.feather').open('rb'))
                        except OSError as error:
                            Logger.warning(f'Annual portfolio input {kind}/{year}: {error}')
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as error:
            Logger.warning(f'Annual portfolio inputs unavailable: {error}')

    @classmethod
    @contextmanager
    def activate(cls, dates: Iterable[int]):
        with ExitStack() as stack:
            reader = cls(dates, stack)
            token = CURRENT.set(reader)
            try:
                yield reader
            finally:
                CURRENT.reset(token)

    def _day(self, kind: str, date: int) -> pd.DataFrame | None:
        key = kind, date // 10000
        if key in self.files and key not in self.frames:
            try:
                source = self.files[key]
                source.seek(0)
                frame = pd.read_feather(source)
                if not COLUMNS[kind].issubset(frame.columns):
                    raise ValueError('Missing required columns')
                self.frames[key] = frame
                if len(self.frames) > 3:
                    self.frames.popitem(last=False)
            except (OSError, ValueError) as error:
                Logger.warning(f'Annual portfolio input {kind}/{key[1]}: {error}')
                del self.files[key]
        frame = self.frames.get(key)
        if frame is None:
            return None
        self.frames.move_to_end(key)
        days = frame.date.to_numpy()
        day = frame.iloc[np.searchsorted(days, date, 'left'):np.searchsorted(days, date, 'right')]
        return None if day.empty else day

    def quote(self, date: int, end: int, price: str) -> Quote | None:
        if price not in PRICES or end != int(DATAVENDOR.td(date, 1)):
            return None
        day = self._day('market', date)
        if day is None:
            return None
        column = f'return_{price}'
        present = day[column].notna()
        if not present.any():
            return None
        return day.loc[present, 'secid'].to_numpy(dtype=np.int64), day.loc[present, column].to_numpy(float)

    def industry(self, date: int) -> pd.DataFrame | None:
        day = self._day('market', date)
        if day is None:
            return None
        return day.dropna(subset=['industry']).set_index('secid')[['industry']].rename(
            columns={'industry': 'indus'}).astype(object)

    def universe(self, dates: Iterable[int], source: Universe):
        dates = sorted(set(map(int, dates)))
        # Annual caches contain top-1000 only. Other pools must resolve their own constituents.
        if source.prepared_mode != 'off' or source.name != 'top-1000':
            return source.get(dates, write_cache=False).rename('univ')
        required = ['st', 'lowprice', 'bse', 'loser', 'warnst']
        frames = []
        missing = []
        for date in dates:
            day = self._day('membership', date)
            if day is None or not set(required).issubset(day.columns) or day[required].isna().any().any():
                missing.append(date)
            else:
                frames.append(day)
        cached = Portfolio.from_dataframe(UniverseMembers.select_members(frames), name='univ')
        if missing:
            fallback = source.get(missing, write_cache=False).rename('univ')
            for port in fallback.ports.values():
                cached.append(port)
            cached.ports = dict(sorted(cached.ports.items()))
        return cached
