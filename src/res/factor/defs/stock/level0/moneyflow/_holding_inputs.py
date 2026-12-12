"""Build and share point-in-time mutual fund inputs for one factor date."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cached_property, lru_cache

import pandas as pd
import polars as pl

from src.data import DATAVENDOR
from src.proj import CALENDAR, DB, Logger

__all__ = ['holding_inputs', 'shared_holding_inputs']

_POSITION = ['fund_id', 'secid', 'symbol']
_VALUES = ['mkv', 'amount', 'stk_mkv_ratio', 'stk_float_ratio']
_VERSION = [*_POSITION, 'ann_date']
_CONFLICT = '_same_day_conflict'
_FileStamp = tuple[int, int, int]


def _file_stamp(source: str, table: str, date: int | None = None) -> _FileStamp:
    stat = DB.path(source, table, date).stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


@lru_cache(maxsize=1)
def _eligible_funds(_stamp: _FileStamp) -> pd.DataFrame:
    funds = DB.load('information', 'mutual_fund_info', missing_ok=False)
    eligible = (
        funds['fund_type'].isin(['混合型', '股票型'])
        & ~funds['invest_type'].isin(['增强指数型', '被动指数型'])
        & ~funds['name'].str.contains('FOF|量化|增强', na=True)
    )
    return funds.loc[eligible, ['fund_id', 'list_date', 'delist_date']]


def _prepare_disclosures(raw: pl.DataFrame, period: int) -> pl.DataFrame:
    variants = (
        raw.filter(pl.col('end_date').eq(period) & pl.col('ann_date').gt(0))
        .select(*_VERSION, pl.col(_VALUES).fill_nan(None))
        # Mapped A-share aliases are one holding. Other instruments can share secid=-1.
        .with_columns(symbol=pl.when(pl.col('secid').ge(0)).then(pl.col('secid').cast(pl.String))
                      .otherwise(pl.col('symbol').cast(pl.String)))
        .drop_nulls(_POSITION)
        .unique()
    )
    # Keep a marker for an unresolved version so it can supersede an older
    # disclosure only from its own announcement date onwards.
    versions = variants.group_by(_VERSION).agg(
        pl.col(_VALUES).first(), pl.len().gt(1).alias(_CONFLICT),
    )
    conflicting = versions.filter(pl.col(_CONFLICT))
    if conflicting.height:
        examples = conflicting.select('fund_id', 'symbol', 'ann_date').sort('fund_id', 'symbol', 'ann_date').head(3).rows()
        Logger.warning(f'Mutual fund holdings {period}: {conflicting.height} same-day conflicts, e.g. {examples}')
    # Keep the existing zero treatment of missing numeric fields, after
    # checking the unfilled values for agreement.
    return versions.with_columns(
        pl.when(~pl.col(_CONFLICT)).then(pl.col(_VALUES).fill_null(0)),
    ).sort('ann_date')


@lru_cache(maxsize=3)
def _quarter_disclosures(period: int, _stamp: _FileStamp) -> pl.DataFrame:
    raw = DB.load_pl('holding', 'mutual_fund', period, missing_ok=False, vb_level='never')
    return _prepare_disclosures(raw, period)


def _full_period(date: int) -> int:
    year, month_day = divmod(date, 10000)
    month = month_day // 100
    if month < 3:
        return (year - 1) * 10000 + 630
    if month < 9:
        return (year - 1) * 10000 + 1231
    return year * 10000 + 630


def _top_period(date: int) -> int:
    year, month_day = divmod(date, 10000)
    month = month_day // 100
    if month < 2:
        return (year - 1) * 10000 + 930
    if month < 5:
        return (year - 1) * 10000 + 1231
    if month < 8:
        return year * 10000 + 331
    if month < 11:
        return year * 10000 + 630
    return year * 10000 + 930


def _visible_positions(versions: pl.DataFrame, asof: int, funds: list[str]) -> pl.DataFrame:
    visible = versions.filter(pl.col('ann_date').le(asof) & pl.col('fund_id').is_in(funds))
    return visible.unique(subset=_POSITION, keep='last').sort(_POSITION)


def _top_positions(visible: pl.DataFrame) -> pl.DataFrame:
    # Non-A-share positions count toward the ten before the output universe filter.
    return (
        visible.filter(~pl.col(_CONFLICT))
        .sort(['fund_id', 'mkv', 'secid', 'symbol'], descending=[False, True, False, False])
        .group_by('fund_id', maintain_order=True).head(10)
        .filter(pl.col('secid').ge(0))
    )


class _StockHoldings:
    def __init__(self, positions: pl.DataFrame):
        self.positions = positions.select('fund_id', 'secid', 'mkv', 'stk_mkv_ratio', 'stk_float_ratio').to_pandas()

    @cached_property
    def _groups(self):
        return self.positions.groupby('secid')

    @cached_property
    def market_value(self) -> pd.Series:
        return self._groups['mkv'].sum()

    @cached_property
    def fund_count(self) -> pd.Series:
        return self._groups['fund_id'].count()

    @cached_property
    def median_weight(self) -> pd.Series:
        return self._groups['stk_mkv_ratio'].median()

    @cached_property
    def float_ratio(self) -> pd.Series:
        return self._groups['stk_float_ratio'].sum()

    @cached_property
    def fund_weight(self) -> pd.Series:
        return self.market_value / self.positions['mkv'].sum()


class _HoldingInputs:
    def __init__(self, date: int):
        self.date = date
        self._quarters: dict[int, pl.DataFrame] = {}

    @cached_property
    def _metadata(self) -> pd.DataFrame:
        return _eligible_funds(_file_stamp('information', 'mutual_fund_info'))

    def _visible(self, period: int, asof: int) -> pl.DataFrame:
        if period not in self._quarters:
            self._quarters[period] = _quarter_disclosures(period, _file_stamp('holding', 'mutual_fund', period))
        metadata = self._metadata
        active = metadata.loc[metadata['list_date'].le(asof) & metadata['delist_date'].gt(asof), 'fund_id'].tolist()
        return _visible_positions(self._quarters[period], asof, active)

    @cached_property
    def _current_positions(self) -> pl.DataFrame:
        return self._visible(_top_period(self.date), self.date)

    @cached_property
    def _current_top(self) -> pl.DataFrame:
        return _top_positions(self._current_positions)

    @cached_property
    def top(self) -> _StockHoldings:
        return _StockHoldings(self._current_top)

    @cached_property
    def full(self) -> _StockHoldings:
        full_period, top_period = _full_period(self.date), _top_period(self.date)
        visible = self._current_positions if full_period == top_period else self._visible(full_period, self.date)
        base = visible.filter(~pl.col(_CONFLICT) & pl.col('secid').ge(0))
        if top_period <= full_period:
            return _StockHoldings(base)
        ambiguous = self._current_positions.filter(pl.col(_CONFLICT) & pl.col('secid').ge(0))
        overlay = pl.concat([self._current_top, ambiguous, base], how='vertical_relaxed')
        overlay = overlay.unique(subset=['fund_id', 'secid'], keep='first', maintain_order=True)
        return _StockHoldings(overlay.filter(~pl.col(_CONFLICT)))

    @cached_property
    def previous_top(self) -> _StockHoldings:
        asof = CALENDAR.cd(self.date, -90)
        return _StockHoldings(_top_positions(self._visible(_top_period(asof), asof)))

    @cached_property
    def market_weight(self) -> pd.Series:
        values = DATAVENDOR.TRADE.get_val(self.date)
        market_value = values.groupby('secid')['circ_mv'].sum()
        return market_value / market_value.sum()

    def relative_median(self) -> pd.Series:
        positions = self.full.positions
        benchmark = positions['secid'].map(self.market_weight * 100)
        ratios = positions['stk_mkv_ratio'] / benchmark
        return ratios.groupby(positions['secid']).median()


_current_inputs: ContextVar[_HoldingInputs | None] = ContextVar('holding_inputs', default=None)


@contextmanager
def shared_holding_inputs(date: int, _members: Sequence[str]) -> Iterator[None]:
    """Share lazily computed inputs during one family attempt."""
    token = _current_inputs.set(_HoldingInputs(date))
    try:
        yield
    finally:
        _current_inputs.reset(token)


def holding_inputs(date: int) -> _HoldingInputs:
    current = _current_inputs.get()
    return current if current is not None and current.date == date else _HoldingInputs(date)
