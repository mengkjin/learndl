"""Plan the bounded raw quote and adjusted-price chain replacement."""
from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256

import pandas as pd

from src.automation.scheduling.rollback_control import RollbackWindow
from src.data import DATAVENDOR
from src.data.util.prices import adjusted
from src.proj import CALENDAR, DB
from src.proj.db.interface.db_path import DBPath
from .rollback_transaction import RollbackStage

__all__ = ['quote_stage']


def quote_stage(window: RollbackWindow, quotes: Mapping[int, pd.DataFrame]) -> RollbackStage:
    """Build one stage from fully fetched quotes while preserving the trusted anchor."""
    dates = tuple(map(int, CALENDAR.range(window.source_start, window.cutoff, 'td', until_today=False)))
    if not dates or dates[0] != window.source_start or dates[-1] != window.cutoff or set(dates) != set(quotes):
        raise ValueError('The frozen quote inputs must cover every affected trading session')
    if int(CALENDAR.td(dates[0], -1)) != window.trusted:
        raise ValueError('The first replacement quote must follow the trusted trading day')
    def check_cutoff() -> None:
        latest = DBPath('trade', 'adjprice').max_date(cache=False)
        if latest > window.cutoff:
            raise ValueError(f'Adjusted prices are already published through {latest}; rollback cutoff would leave a stale suffix')

    check_cutoff()
    frames = {date: quotes[date].sort_values('secid').reset_index(drop=True).copy(deep=True) for date in dates}
    fingerprint = sha256()
    for date, frame in frames.items():
        adjusted.validate_day(frame, date)
        fingerprint.update(repr((date, tuple(zip(frame.columns, map(str, frame.dtypes))))).encode())
        fingerprint.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    anchor = DB.path('trade', 'day', window.trusted)
    anchor_adjusted = DB.path('trade', 'adjprice', window.trusted)
    anchor_day = DB.load('trade', 'day', window.trusted, vb_level='never')
    adjusted.validate_day(anchor_day, window.trusted)
    if not adjusted.covers_day(DB.load('trade', 'adjprice', window.trusted, vb_level='never'),
                               anchor_day, window.trusted):
        raise ValueError('The trusted trading day has no valid adjusted-price anchor')
    raw = tuple(DB.path('trade', 'day', date) for date in dates)
    prices = tuple(DB.path('trade', 'adjprice', date) for date in dates)
    receipts = tuple(path.with_suffix('.source.json') for path in prices)
    description = DB.path('information', 'description')

    def write() -> None:
        check_cutoff()
        try:
            adjusted.replace_day_chain(frames)
        finally:
            DATAVENDOR.TRADE.clear_all()

    def verify() -> None:
        check_cutoff()
        for date, path in zip(dates, raw, strict=True):
            saved = pd.read_feather(path)
            pd.testing.assert_frame_equal(
                saved.sort_values('secid').reset_index(drop=True),
                frames[date].sort_values('secid').reset_index(drop=True),
                check_dtype=False,
            )
            if not adjusted.fresh(date):
                raise ValueError(f'Adjusted-price receipt is missing or stale at {date}')

    return RollbackStage('quotes', raw + prices + receipts, write, verify,
                         inputs=(anchor, anchor_adjusted, description), input_fingerprint=fingerprint.hexdigest())
