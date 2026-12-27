"""Prepare shared inputs for the UMR calculators for one target date."""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cached_property
from typing import NamedTuple

import numpy as np
import pandas as pd
import polars as pl

from src.data import DATAVENDOR
from src.proj import CALENDAR, DB, Const
from src.res.factor.calculator.factor_families import FactorFamily, register_factor_family
from src.shared.numeric.transform import time_weight

__all__ = ['UMR_FAMILY', 'UMR_FACTORS', 'RISK_FIELDS', 'shared_umr_inputs', 'umr_inputs', 'rolling_risk']

RISK_FIELDS = (
    'true_range', 'turnover', 'large_buy_pdev', 'small_buy_pct',
    'sqrt_avg_size', 'open_close_pct', 'ret_volatility', 'ret_skewness',
)


class _Request(NamedTuple):
    months: int
    risk_window: int
    adjust_events: bool


UMR_FACTORS = {
    f'umr_{version}_{months}m': _Request(months, 10, version == 'new')
    for version in ('raw', 'new')
    for months in (1, 3, 6, 12)
}


class _UmrInputs:
    def __init__(self, date: int, requests: Iterable[_Request]):
        self.date = date
        self.end = int(CALENDAR.td(date))
        self.requests = frozenset(requests)
        self._returns: dict[int, tuple[pd.DataFrame, np.ndarray]] = {}

    @cached_property
    def _first_risk_date(self) -> int:
        return DB.min_date('exposure', 'daily_risk')

    def risk_start(self, months: int, risk_window: int, adjust_events: bool) -> int:
        start, _ = CALENDAR.td_start_end(self.date, months, 'm')
        lookback = 2 * risk_window if adjust_events else risk_window
        return max(int(CALENDAR.td(start, 1 - lookback)), self._first_risk_date)

    @cached_property
    def _risk_panel(self) -> pd.DataFrame:
        start = min(self.risk_start(*request) for request in self.requests)
        return DATAVENDOR.EXPO.get_risks(start, self.end, field=RISK_FIELDS, pivot=True)

    def risks(self, field: str, start: int) -> pd.DataFrame:
        # A multi-field pivot can carry dates and stocks absent from an individual field.
        panel = self._risk_panel
        if field not in panel.columns.get_level_values(0):
            return pd.DataFrame(index=pd.Index([], name='date'), columns=pd.Index([], name='secid'))
        field_panel = panel.xs(field, axis=1, level=0)
        assert isinstance(field_panel, pd.DataFrame)
        return field_panel.loc[start:].dropna(how='all').dropna(how='all', axis='columns')

    def returns(self, months: int) -> tuple[pd.DataFrame, np.ndarray]:
        if months not in self._returns:
            start, end = CALENDAR.td_start_end(self.date, months, 'm')
            rets = DATAVENDOR.TRADE.get_returns(start, end, mask=True)
            market = DATAVENDOR.TRADE.get_market_return(start, end)
            excess = rets - market.values
            n_days = len(excess)
            self._returns[months] = excess, time_weight(n_days, n_days // 2).reshape(-1, 1)
        return self._returns[months]

    @cached_property
    def risk_exposures(self) -> pd.DataFrame:
        return DATAVENDOR.RISK.get_exp(self.date, ['secid', 'size'] + Const.Factor.RISK.indus).set_index('secid')

    @cached_property
    def disclosure_dates(self) -> pd.DataFrame:
        quarters = CALENDAR.qe_trailing(self.date, 5)
        from src.data.loader.financial_versions import active_financial_versions

        if active_financial_versions() is not None:
            report = DATAVENDOR.FINA.observable('disclosure', tuple(map(int, quarters)), self.date)
            columns = ['secid', 'available_date']
            dates = report.reindex(columns=columns).dropna().rename(columns={'available_date': 'date'})
            return dates.astype({'secid': int, 'date': int})
        report = DATAVENDOR.FINA.gets(quarters, 'disclosure')
        dates = report[['secid', 'actual_date']].dropna().rename(columns={'actual_date': 'date'})
        return dates.assign(date=dates['date'].astype(int))

    @cached_property
    def market_event_dates(self) -> np.ndarray:
        events = ('high_level_switch', 'platform_breakout', 'selloff_rebound')
        dates = [DB.load('market_factor', event).query(f'{event} == 1')['date'].to_numpy() for event in events]
        return np.unique(np.concatenate(dates))


_current_inputs: ContextVar[_UmrInputs | None] = ContextVar('umr_inputs', default=None)


@contextmanager
def shared_umr_inputs(date: int, factor_names: Iterable[str]) -> Iterator[None]:
    """Share lazy inputs among the named calculators for one execution date."""
    requests = [UMR_FACTORS[name] for name in factor_names if name in UMR_FACTORS]
    token = _current_inputs.set(_UmrInputs(date, requests) if requests else None)
    try:
        yield
    finally:
        _current_inputs.reset(token)


UMR_FAMILY = register_factor_family(FactorFamily('umr', tuple(UMR_FACTORS), prepare=shared_umr_inputs))


def umr_inputs(date: int, months: int, risk_window: int, *, adjust_events: bool) -> _UmrInputs:
    """Get the active inputs or create inputs for an independent calculator call."""
    request = _Request(months, risk_window, adjust_events)
    active = _current_inputs.get()
    if active is not None and active.date == date and request in active.requests:
        return active
    return _UmrInputs(date, (request,))


def rolling_risk(frame: pd.DataFrame, window: int, *, minimum: bool = False) -> pd.DataFrame:
    """Roll over dense date rows independently for each security."""
    if frame.empty or window <= 0:
        rolling = frame.rolling(window)
        return rolling.min() if minimum else rolling.mean()

    values = np.ascontiguousarray(frame.to_numpy(dtype=np.float64, na_value=np.nan).T)
    securities = np.repeat(np.arange(values.shape[0], dtype=np.int32), values.shape[1])
    risk = pl.Series('risk', values.ravel(), nan_to_null=True)
    # pandas treats infinities as missing in rolling calculations.
    risk = risk.set(risk.is_infinite(), None)
    expr = pl.col('risk').rolling_min(window) if minimum else pl.col('risk').rolling_mean(window)
    result = pl.DataFrame({'security': securities, 'risk': risk}).select(expr.over('security'))
    return pd.DataFrame(result.to_series().to_numpy().reshape(values.shape).T,
                        index=frame.index, columns=frame.columns)
