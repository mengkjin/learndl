"""
Static valuation factors for the project
"""
from __future__ import annotations
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import numpy as np
import pandas as pd

from typing import Literal , TypeAlias

from src.data import DATAVENDOR
from src.data.loader.financial_data import FinData, QtrMethod, financial_observation_cache
from src.proj import Base, Dates
from src.res.factor.calculator import ValueFactor

__all__ = [
    'btop' , 'btop_rank1y' , 'btop_rank3y' , 
    'dtop' , 'dtop_rank1y' , 'dtop_rank3y' , 
    'ebitev_ttm' , 'ebitev_ttm_rank1y' , 'ebitev_ttm_rank3y' , 
    'ebitdaev_ttm' , 'ebitdaev_ttm_rank1y' , 'ebitdaev_ttm_rank3y' , 
    'etop_ttm' , 'etop_ttm_rank1y' , 'etop_ttm_rank3y' , 
    'etop_dedt_ttm' , 'etop_dedt_ttm_rank1y' , 'etop_dedt_ttm_rank3y' , 
    'etop' , 'etop_rank1y' , 'etop_rank3y' , 
    'fcfetop_ttm' , 'fcfetop_ttm_rank1y' , 'fcfetop_ttm_rank3y' , 
    'fcfetop_qtr' , 'fcfetop_qtr_rank1y' , 'fcfetop_qtr_rank3y' , 
    'cfotop_ttm' , 'cfotop_ttm_rank1y' , 'cfotop_ttm_rank3y' , 
    'cfotop' , 'cfotop_rank1y' , 'cfotop_rank3y' , 
    'stop_ttm' , 'stop_ttm_rank1y' , 'stop_ttm_rank3y' , 
    'stop' , 'stop_rank1y' , 'stop_rank3y' , 
    'cfev' , 'cfev_rank1y' , 'cfev_rank3y' , 
    'cfev_ttm' , 'cfev_ttm_rank1y' , 'cfev_ttm_rank3y' , 
    'ReindexLike', 'DenominatorType', 'calc_valuation',
    'get_ev', 'get_ev_hist', 'get_denominator', 'get_denominator_hist', 'valuation_latest',
    'valuation_rank1y', 'valuation_rank3y',
]

ReindexLike : TypeAlias = Literal['numerator' , 'denominator']
DenominatorType : TypeAlias = Literal['mv' , 'cp' , 'ev'] | str

_DENOMINATORS: ContextVar[Callable[[str, int, int, int], pd.DataFrame] | None] = ContextVar(
    'replay_valuation_denominators', default=None)
_BANKS: ContextVar[Callable[[int], pd.Series] | None] = ContextVar('replay_bank_membership', default=None)


def _banks(day: int) -> pd.Series:
    return DATAVENDOR.INFO.get_indus(day)['indus'].eq('bank')


@contextmanager
def _replay_valuation_cache():
    """Share immutable market and EV inputs for the rolling ranks in one frozen worker."""
    denominator = _DENOMINATORS.set(lru_cache(maxsize=4)(get_denominator_hist))
    banks = _BANKS.set(lru_cache(maxsize=800)(_banks))
    try:
        yield
    finally:
        _BANKS.reset(banks)
        _DENOMINATORS.reset(denominator)


def calc_valuation(
    numerator : pd.DataFrame | pd.Series | float | int , 
    denominator : pd.DataFrame | pd.Series | float | int , 
    pct = True , reindex_like : ReindexLike = 'denominator'
):
    if isinstance(numerator , pd.DataFrame) and isinstance(denominator , pd.DataFrame):
        union_index = numerator.index.union(denominator.index).sort_values()
        if reindex_like == 'numerator':
            denominator = denominator.reindex(index = union_index).ffill().reindex_like(numerator)
        else:
            numerator = numerator.reindex(index = union_index).ffill().reindex_like(denominator)
    ratio = numerator / denominator
    if isinstance(ratio, (pd.Series, pd.DataFrame)):
        ratio = ratio.where(np.isfinite(ratio))
    if isinstance(ratio , pd.DataFrame):
        if pct: 
            ratio = ratio.rank(pct=True)
        return ratio.tail(1).iloc[-1]
    elif isinstance(ratio , pd.Series):
        if pct: 
            raise ValueError(f'If valuation is pd.Series, pct is not a proper input')
            ratio = ratio.rank(pct=True)
        return ratio
    else:
        raise TypeError(f'type incorrect: {type(numerator)} , {type(denominator)}')
    
def get_ev(date: int):
    mv = DATAVENDOR.TRADE.get_val(date , ['secid','total_mv']).set_index(['secid'])['total_mv'].sort_index()
    liab = DATAVENDOR.BS.acc_latest('total_liab' , date).reindex(mv.index, fill_value=0)
    debt = DATAVENDOR.BS.acc_latest('bond_payable' , date).reindex(mv.index, fill_value=0)
    cash = DATAVENDOR.BS.acc_latest('money_cap' , date).reindex(mv.index, fill_value=0)
    indus = DATAVENDOR.INFO.get_indus(date)['indus'].reindex(mv.index)
    added = debt.where(indus == 'bank' , liab - cash)
    ev = mv + added
    return ev

def get_ev_hist(date: int , n_year : int = 1 , date_step : int = 1):
    start , end = DATAVENDOR.CALENDAR.td_start_end(date , n_year , 'y')
    mv   = DATAVENDOR.TRADE.get_specific_data(
        start , end , 'val' , 'total_mv' , prev = False , pivot = True , date_step = date_step
    )
    with financial_observation_cache():
        liab, debt, cash = (FinData.latest_panel(f'bs@{field}@acc', mv.index, absent=0).reindex(
            columns=mv.columns, fill_value=0) for field in ('total_liab', 'bond_payable', 'money_cap'))
    bank_at = _BANKS.get() or _banks
    bank = pd.DataFrame([bank_at(int(day))
                         for day in mv.index], index=mv.index).reindex(columns=mv.columns).eq(True)
    return mv + debt.where(bank, liab - cash)

def get_denominator(denominator : DenominatorType , date : int):
    if denominator == 'mv':
        v = DATAVENDOR.TRADE.get_val(date , ['secid','total_mv']).set_index(['secid'])['total_mv'].sort_index()
    elif denominator == 'cp':
        v = DATAVENDOR.TRADE.get_trd(date , ['secid','close']).set_index(['secid'])['close'].sort_index()
    elif denominator == 'ev':
        v = get_ev(date)
    else:
        raise KeyError(denominator)
    return v

def get_denominator_hist(denominator: DenominatorType, date: int, n_year: int, date_step: int):
    start, end = DATAVENDOR.CALENDAR.td_start_end(date, n_year, 'y')
    if denominator == 'ev':
        values = get_ev_hist(date, n_year, date_step)
    else:
        table, field = {'mv': ('val', 'total_mv'), 'cp': ('trd', 'close')}[denominator]
        values = DATAVENDOR.TRADE.get_specific_data(
            start, end, table, field, prev=False, pivot=True, date_step=date_step)
    dates = DATAVENDOR.CALENDAR.range(start, end, 'td')[::-date_step][::-1]
    return values.reindex(dates)


def valuation_latest(numerator : str , denominator , date : int , qtr_method = 'diff'):
    kwargs = {'qtr_method' : qtr_method} if numerator.startswith('indi') else {}
    num = DATAVENDOR.get_fin_latest(numerator , date , **kwargs)
    den = get_denominator(denominator , date)
    return calc_valuation(num , den , pct = False)

def _valuation_panel(numerator: str, denominator: DenominatorType, date: int,
                     years: int, step: int, qtr_method: QtrMethod = 'diff') -> pd.DataFrame:
    with financial_observation_cache():
        den = (_DENOMINATORS.get() or get_denominator_hist)(denominator, date, years, step)
        num = FinData.latest_panel(numerator, den.index, qtr_method)
    ratio = num / den
    return ratio.where(np.isfinite(ratio)).rename_axis(columns='secid')


def valuation_rank1y(numerator: str, denominator: DenominatorType, date: int, qtr_method: QtrMethod = 'diff'):
    return _valuation_panel(numerator, denominator, date, 1, 1, qtr_method).rank(pct=True).iloc[-1]


def valuation_rank3y(numerator: str, denominator: DenominatorType, date: int, qtr_method: QtrMethod = 'diff'):
    return _valuation_panel(numerator, denominator, date, 3, 21, qtr_method).rank(pct=True).iloc[-1]


class btop(ValueFactor):
    update_step = 1
    init_date = 20110101
    description = '市净率倒数'
    
    def calc_factor(self, date: int):
        return valuation_latest('equ@qtr' , 'mv' , date)
    
class btop_rank1y(ValueFactor):
    init_date = 20110101
    description = '市净率倒数,1年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank1y('equ@qtr' , 'mv' , date)
    
class btop_rank3y(ValueFactor):
    init_date = 20110101
    description = '市净率倒数,3年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank3y('equ@qtr' , 'mv' , date)
    
class dtop(ValueFactor):
    update_step = 1
    init_date = 20110101
    description = '滚动分红率'
    
    def calc_factor(self, date: int):
        from src.data.preprocess.factor_sequence.dividend import dividend_values
        source = DATAVENDOR.TRADE.get_val(date)
        return dividend_values(source, DATAVENDOR.secid(date))
    

class dtop_rank1y(ValueFactor):
    init_date = 20110101
    description = '股东分红率,1年分位数'
    
    def calc_factor(self, date: int):
        start , end = DATAVENDOR.CALENDAR.td_start_end(date , 1 , 'y')
        dv_ttm = DATAVENDOR.TRADE.get_val_data(start , end , 'dv_ttm' , prev=False , pivot=True)
        return calc_valuation(dv_ttm , 1 , pct = True)
    
class dtop_rank3y(ValueFactor):
    init_date = 20110101
    description = '股东分红率,3年分位数'
    
    def calc_factor(self, date: int):
        start , end = DATAVENDOR.CALENDAR.td_start_end(date , 3 , 'y')
        dv_ttm = DATAVENDOR.TRADE.get_specific_data(
            start , end , 'val' , 'dv_ttm' , prev=False , pivot=True , date_step = 21
        )
        return calc_valuation(dv_ttm , 1 , pct = True)

class ebitev_ttm(ValueFactor):
    init_date = 20110101
    description = 'EBIT/EV'
    
    def calc_factor(self, date: int):
        return valuation_latest('ebit@ttm' , 'ev' , date)

class ebitev_ttm_rank1y(ValueFactor):
    init_date = 20110101
    description = 'EBIT/EV,1年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank1y('ebit@ttm' , 'ev' , date)

class ebitev_ttm_rank3y(ValueFactor):
    init_date = 20110101
    description = 'EBIT/EV,3年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank3y('ebit@ttm' , 'ev' , date)
    
class ebitdaev_ttm(ValueFactor):
    init_date = 20110101
    description = 'EBITDA/EV'
    
    def calc_factor(self, date: int):
        return valuation_latest('ebitda@ttm' , 'ev' , date)

class ebitdaev_ttm_rank1y(ValueFactor):
    init_date = 20110101
    description = 'EBITDA/EV,1年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank1y('ebitda@ttm' , 'ev' , date)

class ebitdaev_ttm_rank3y(ValueFactor):
    init_date = 20110101
    description = 'EBITDA/EV,3年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank3y('ebitda@ttm' , 'ev' , date)
    
class etop_ttm(ValueFactor):
    init_date = 20110101
    description = 'TTM市盈率倒数'
    
    def calc_factor(self, date: int):
        return valuation_latest('npro@ttm' , 'mv' , date)
    
class etop_ttm_rank1y(ValueFactor):
    init_date = 20110101
    description = 'TTM市盈率倒数,1年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank1y('npro@ttm' , 'mv' , date)
    
class etop_ttm_rank3y(ValueFactor):
    init_date = 20110101
    description = 'TTM市盈率倒数,3年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank3y('npro@ttm' , 'mv' , date)
    
class etop_dedt_ttm(ValueFactor):
    init_date = 20110101
    description = 'TTM扣非市盈率倒数'
    
    def calc_factor(self, date: int):
        return valuation_latest('dedt@ttm' , 'mv' , date)
    
class etop_dedt_ttm_rank1y(ValueFactor):
    init_date = 20110101
    description = 'TTM扣非市盈率倒数,1年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank1y('dedt@ttm' , 'mv' , date)
    
class etop_dedt_ttm_rank3y(ValueFactor):
    init_date = 20110101
    description = 'TTM扣非市盈率倒数,3年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank3y('dedt@ttm' , 'mv' , date)

class etop(ValueFactor):
    update_step = 1
    init_date = 20110101
    description = '单季度市盈率倒数'
    
    def calc_factor(self, date: int):
        return valuation_latest('npro@qtr' , 'mv' , date)

class etop_rank1y(ValueFactor):
    init_date = 20110101
    description = '单季度市盈率倒数,1年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank1y('npro@qtr' , 'mv' , date)
    
class etop_rank3y(ValueFactor):
    init_date = 20110101
    description = '单季度市盈率倒数,3年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank3y('npro@qtr' , 'mv' , date)
    

def _fcfe_rank(date: int, transform: str, start: int, years: int, step: int) -> pd.Series:
    window = _valuation_panel(f'fcfe@{transform}', 'mv', date, years, step)
    window = window.loc[window.index >= start]
    return window.rank(pct=True).iloc[-1]


class _FCFEFactor(ValueFactor):
    """Limit project factor reads to the corresponding self-calculated window."""

    @classmethod
    def stored_dates(cls, start: int | None = None, end: int | None = None, step: int = 1) -> Dates:
        return super().stored_dates(start=max(start or cls.init_date, cls.init_date), end=end, step=step)

    def load_factor(self, date: int | None = None, closest=False) -> pd.DataFrame:
        if date is not None:
            if date < self.init_date:
                return pd.DataFrame()
            if closest:
                available = self.stored_dates(end=date)
                if available.empty:
                    return pd.DataFrame()
                date = int(available.max)
        return super().load_factor(date, closest=False)

    @classmethod
    def Loads(cls, dates: Base.intDates, normalize=False, closest=False,
              fill_method: Base.lit.FactorFillNanMethod = 'drop') -> pd.DataFrame:
        eligible = Dates(dates).slice(start=cls.init_date)
        if eligible.empty:
            return pd.DataFrame()
        if closest:
            stored = cls.stored_dates()
            if stored.empty:
                return pd.DataFrame()
            eligible = eligible.slice(start=int(stored.min))
        return super().Loads(eligible, normalize=normalize, closest=closest, fill_method=fill_method)


class fcfetop_ttm(_FCFEFactor):
    init_date = 20191101
    description = 'TTM自算股权自由现金流量/市值'

    def calc_factor(self, date: int):
        return valuation_latest('fcfe@ttm', 'mv', date)


class fcfetop_ttm_rank1y(_FCFEFactor):
    init_date = 20201102
    description = 'TTM自算股权自由现金流量/市值,1年分位数'

    def calc_factor(self, date: int):
        return _fcfe_rank(date, 'ttm', fcfetop_ttm.init_date, 1, 1)


class fcfetop_ttm_rank3y(_FCFEFactor):
    init_date = 20221101
    description = 'TTM自算股权自由现金流量/市值,3年分位数'

    def calc_factor(self, date: int):
        return _fcfe_rank(date, 'ttm', fcfetop_ttm.init_date, 3, 21)


class fcfetop_qtr(_FCFEFactor):
    init_date = 20190506
    description = '单季度自算股权自由现金流量/市值'

    def calc_factor(self, date: int):
        return valuation_latest('fcfe@qtr', 'mv', date)


class fcfetop_qtr_rank1y(_FCFEFactor):
    init_date = 20200506
    description = '单季度自算股权自由现金流量/市值,1年分位数'

    def calc_factor(self, date: int):
        return _fcfe_rank(date, 'qtr', fcfetop_qtr.init_date, 1, 1)


class fcfetop_qtr_rank3y(_FCFEFactor):
    init_date = 20220505
    description = '单季度自算股权自由现金流量/市值,3年分位数'

    def calc_factor(self, date: int):
        return _fcfe_rank(date, 'qtr', fcfetop_qtr.init_date, 3, 21)


class cfotop_ttm(ValueFactor):
    init_date = 20110101
    description = 'TTM经营现金流/市值'
    
    def calc_factor(self, date: int):
        return valuation_latest('ncfo@ttm' , 'mv' , date)

class cfotop_ttm_rank1y(ValueFactor):
    init_date = 20110101
    description = 'TTM经营现金流/市值,1年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank1y('ncfo@ttm' , 'mv' , date)
    
class cfotop_ttm_rank3y(ValueFactor):
    init_date = 20110101
    description = 'TTM经营现金流/市值,3年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank3y('ncfo@ttm' , 'mv' , date)

class cfotop(ValueFactor):
    init_date = 20110101
    description = '单季度经营现金流/市值'
    
    def calc_factor(self, date: int):
        return valuation_latest('ncfo@qtr' , 'mv' , date)

class cfotop_rank1y(ValueFactor):
    init_date = 20110101
    description = '单季度经营现金流/市值,1年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank1y('ncfo@qtr' , 'mv' , date)
    
class cfotop_rank3y(ValueFactor):
    init_date = 20110101
    description = '单季度经营现金流/市值,3年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank3y('ncfo@qtr' , 'mv' , date)
    
class stop_ttm(ValueFactor):
    init_date = 20110101
    description = 'TTM市销率倒数'
    
    def calc_factor(self, date: int):
        return valuation_latest('sales@ttm' , 'mv' , date)
    
class stop_ttm_rank1y(ValueFactor):
    init_date = 20110101
    description = 'TTM市销率倒数,1年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank1y('sales@ttm' , 'mv' , date)
    
class stop_ttm_rank3y(ValueFactor):
    init_date = 20110101
    description = 'TTM市销率倒数,3年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank3y('sales@ttm' , 'mv' , date)

class stop(ValueFactor):
    update_step = 1
    init_date = 20110101
    description = '单季度市销率倒数'
    
    def calc_factor(self, date: int):
        return valuation_latest('sales@qtr' , 'mv' , date)

class stop_rank1y(ValueFactor):
    init_date = 20110101
    description = '单季度市销率倒数,1年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank1y('sales@qtr' , 'mv' , date)
    
class stop_rank3y(ValueFactor):
    init_date = 20110101
    description = '单季度市销率倒数,3年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank3y('sales@qtr' , 'mv' , date)
    
class cfev(ValueFactor):
    init_date = 20110101
    description = '单季度经营性现金流/EV'
    
    def calc_factor(self, date: int):
        return valuation_latest('ncfo@qtr' , 'ev' , date)
    
class cfev_rank1y(ValueFactor):
    init_date = 20110101
    description = '单季度经营性现金流/EV,1年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank1y('ncfo@qtr' , 'ev' , date)
    
class cfev_rank3y(ValueFactor):
    init_date = 20110101
    description = '单季度经营性现金流/EV,3年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank3y('ncfo@qtr' , 'ev' , date)

    
class cfev_ttm(ValueFactor):
    init_date = 20110101
    description = 'TTM经营性现金流/EV'
    
    def calc_factor(self, date: int):
        return valuation_latest('ncfo@ttm' , 'ev' , date)
    
class cfev_ttm_rank1y(ValueFactor):
    init_date = 20110101
    description = 'TTM经营性现金流/EV,1年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank1y('ncfo@ttm' , 'ev' , date)
    
class cfev_ttm_rank3y(ValueFactor):
    init_date = 20110101
    description = 'TTM经营性现金流/EV,3年分位数'
    
    def calc_factor(self, date: int):
        return valuation_rank3y('ncfo@ttm' , 'ev' , date)

