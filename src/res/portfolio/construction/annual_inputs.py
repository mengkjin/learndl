"""Read pinned annual tables as portfolio quotes, industries and constituent portfolios."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from contextlib import ExitStack, contextmanager
from typing import BinaryIO, TYPE_CHECKING

import numpy as np
import pandas as pd

from src.data import DATAVENDOR
from src.proj import Logger
from . import annual_store as store
from .market_inputs import CURRENT, Quote

if TYPE_CHECKING:
    from src.res.portfolio.portfolio import Portfolio
    from src.res.portfolio.universe import Universe

__all__ = ['AnnualPortfolioInputs']


class AnnualPortfolioInputs:
    """One read-only view of the requested annual files for a portfolio evaluation."""

    def __init__(self, dates: Iterable[int], stack: ExitStack):
        self.files: dict[tuple[str, int], BinaryIO] = {}
        self.frames: OrderedDict[tuple[str, int], pd.DataFrame] = OrderedDict()
        root = store.cache_root()
        try:
            with store.snapshot(root) as (folder, manifest):
                for year in {int(d) // 10000 for d in dates}.intersection(map(int, manifest['years'])):
                    for kind in store.KINDS:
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
                if not store.COLUMNS[kind].issubset(frame.columns):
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
        if price not in store.PRICES or end != int(DATAVENDOR.td(date, 1)):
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

    def universe(self, dates: Iterable[int], source: Universe) -> Portfolio:
        from src.res.portfolio.portfolio import Portfolio
        from src.res.universe.universe import UniverseMembers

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
