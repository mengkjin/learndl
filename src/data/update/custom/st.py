"""Publish listed stocks' effective ST status and consecutive exchange sessions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.proj import Base, CALENDAR, DB
from src.data.update.custom.basic import BasicCustomUpdater
from src.data.update.schedule import UpdateStage

__all__ = ['STUpdater', 'STHistory']


class STHistory:
    """Resolve observed short names over listing periods without using today's name."""

    def __init__(self, listings: pd.DataFrame, names: pd.DataFrame, sessions: np.ndarray):
        if not len(sessions) or np.any(np.diff(sessions) <= 0):
            raise ValueError('Expected ordered, unique ST calendar sessions')
        self.sessions = sessions
        stocks = listings.loc[
            listings.exchange_name.isin(['SSE', 'SZSE', 'BSE']) & listings.secid.ge(0) & listings.list_dt.gt(0),
            ['secid', 'list_dt', 'delist_dt'],
        ].drop_duplicates().sort_values(['secid', 'list_dt'], ignore_index=True)
        names = names.loc[names.secid.ge(0), ['secid', 'name', 'start_date', 'end_date', 'ann_date']]
        if stocks.empty or names.empty or stocks.isna().any().any() or names.isna().any().any():
            raise ValueError('Missing listing or name history for ST status')
        self.ids = stocks.secid.to_numpy(dtype=np.int64)
        self.listed = stocks.list_dt.to_numpy()
        self.delisted = stocks.delist_dt.to_numpy()
        spans = names.merge(stocks.assign(asset=stocks.index), on='secid')
        # End dates in namechange include the final day under that name.
        # A late announcement cannot retroactively supply an earlier training feature.
        start = spans[['list_dt', 'start_date', 'ann_date']].max(axis=1)
        spans['begin'] = sessions.searchsorted(start)
        spans['stop'] = np.minimum(sessions.searchsorted(spans.end_date, side='right'),
                                   sessions.searchsorted(spans.delist_dt))
        spans['marked'] = spans.name.str.strip().str.match(r'^[GS]?\*?ST')
        spans = spans.loc[spans.begin < spans.stop].sort_values(['asset', 'begin', 'stop'])
        if spans.empty:
            raise ValueError('No usable ST history in the requested calendar')
        # Merge touching ST intervals in trading-session coordinates. A switch
        # between ST and *ST or a rename over a weekend continues the same run.
        prior_stop = spans.groupby('asset').stop.cummax().shift()
        same = spans.asset.eq(spans.asset.shift())
        changed = spans.marked.ne(spans.marked.shift())
        if (same & changed & spans.begin.lt(prior_stop)).any():
            raise ValueError('Conflicting ST status for overlapping name records')
        new_run = ~same | changed | spans.begin.gt(prior_stop)
        self.begin = spans.begin.to_numpy()
        self.stop = spans.stop.to_numpy()
        self.asset = spans.asset.to_numpy()
        self.run = spans.begin.where(new_run).ffill().to_numpy(dtype=np.int64)
        self.marked = spans.marked.to_numpy(dtype=bool)

    @classmethod
    def load(cls, end: int) -> STHistory:
        """Keep the period before the first output day for exact run lengths."""
        return cls(DB.load('information', 'description', missing_ok=False),
                   DB.load('information', 'change_name', missing_ok=False),
                   CALENDAR.range(CALENDAR.calendar_start(), end, 'td', until_today=False))

    def day(self, date: int) -> pd.DataFrame:
        pos = int(self.sessions.searchsorted(date))
        if pos == len(self.sessions) or self.sessions[pos] != date:
            raise ValueError(f'Not an ST calendar session: {date}')
        listed = (self.listed <= date) & (date < self.delisted)
        active = (self.begin <= pos) & (pos < self.stop)
        lengths = np.full(len(self.ids), -1, dtype=np.int32)
        lengths[self.asset[active]] = np.where(self.marked[active], pos - self.run[active] + 1, 0)
        values = lengths[listed]
        if not np.any(values >= 0) or len(np.unique(self.ids[listed])) != len(values):
            raise ValueError(f'Empty name coverage or duplicate listings at {date}')
        days = pd.Series(values, dtype='Int32').mask(values < 0)
        return pd.DataFrame({'date': date, 'secid': self.ids[listed], 'st': days.gt(0), 'st_days': days})


class STUpdater(BasicCustomUpdater):
    """Materialize effective ST status independently of portfolio risk exclusions."""

    UPDATE_STAGE = UpdateStage.AFTER_CORE
    DB_SRC = 'exposure'
    DB_KEY = 'st'
    START_DATE = 20050101
    SOURCE_DATE_FLOOR = ('trade', 'day')

    @classmethod
    def proceed_update(cls, start: int | None = None, end: int | None = None,
                       overwrite: bool = False, **kwargs) -> Base.UpdateFlag:
        first = max(start or cls.START_DATE, cls.START_DATE)
        last = CALENDAR.updated(end)
        if first > last:
            return Base.UpdateFlag.SKIPPED
        # The scheduled update must not bootstrap decades of data during the first daily run.
        # Explicit maintenance ranges keep the full history and the same run-length calculation.
        if kwargs.get('update_type') == Base.UpdateType.UPDATE and not overwrite:
            first = max(first, CALENDAR.td(last, -19).as_int())
        stored = set() if overwrite else set(DB.dates(cls.DB_SRC, cls.DB_KEY, start=first, end=last))
        dates = sorted(int(d) for d in DB.dates('trade', 'day', start=first, end=last) if d not in stored)
        if not dates:
            return Base.UpdateFlag.SKIPPED
        history = STHistory.load(dates[-1])
        unknown = 0
        for date in dates:
            frame = history.day(date)
            unknown += int(frame.st.isna().sum())
            if not DB.save(frame, cls.DB_SRC, cls.DB_KEY, date, overwrite=overwrite, vb_level='never'):
                raise RuntimeError(f'Unable to publish ST status at {date}')
        cls.logger.info(f'ST status: {len(dates)} sessions, {unknown} rows without name coverage')
        return Base.UpdateFlag.SUCCESS
