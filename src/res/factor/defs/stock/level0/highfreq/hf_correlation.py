"""
High frequency correlation factors for stock level0
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar

import polars as pl

from src.data import DATAVENDOR
from src.res.factor.calculator import HfCorrelationFactor


__all__ = [
    'inday_mkt_beta' , 'inday_mkt_corr' , 'inday_ret_autocorr' , 
    'inday_vol_ret1_corr' , 'inday_vol_vwap_corr' , 'inday_vol_autocorr' ,
    'inday_mkt_beta_std' , 'inday_mkt_corr_std' , 'inday_ret_autocorr_std' , 
    'inday_vol_ret1_corr_std' , 'inday_vol_vwap_corr_std' , 'inday_vol_autocorr_std'
]

def eval_corr_expression(expression : str):
    """expression : val1@lag1,val2@lag2,beta"""
    default_expression = {
        'beta' : 'ret,mkt,True' ,
        'corr' : 'ret,mkt' ,
        'vol_vwap' : 'volume,vwap' ,
        'vol_ret1' : 'volume,ret@1' ,
        'vol_autocorr' : 'volume,volume@1' ,
        'ret_autocorr' : 'ret,ret@1' ,
    }
    expression = default_expression.get(expression , expression)
    comps = expression.split(',')
    assert len(comps) in [2 , 3] , f'expression must be in the format of val1@lag1,val2@lag2(,beta) , got {expression}'
    vl1 = comps[0].split('@')
    vl2 = comps[1].split('@')
    beta = bool(eval(comps[2])) if len(comps) > 2 else False
    return {'val1' : vl1[0] , 'lag1' : int(vl1[1]) if len(vl1) > 1 else 0 , 
            'val2' : vl2[0] , 'lag2' : int(vl2[1]) if len(vl2) > 1 else 0 , 
            'beta' : beta}

# Only the nightly worker activates this window. Ordinary factor calls read from MKLINE.
_daily_summaries: ContextVar[dict[int, dict[str, pl.DataFrame]] | None] = ContextVar('hf_daily_correlations', default=None)
WINDOW = 20


@contextmanager
def shared_correlation_window(summaries, date, factors, guard):
    """Prepare missing stock-level observations once per source day, using the existing formula."""
    days = list(map(int, DATAVENDOR.CALENDAR.trailing(date, WINDOW, 'td')))
    expressions = {factor.daily_expression for factor in factors}
    for expired in summaries.keys() - set(days):
        del summaries[expired]
    specs = {expr: eval_corr_expression(expr) for expr in sorted(expressions)}
    for day in days:
        daily = summaries.setdefault(day, {})
        missing = [expr for expr in specs if expr not in daily]
        if missing:
            guard()
            try:
                with_ret = any(specs[expr][col] in ('ret', 'mkt') for expr in missing for col in ('val1', 'val2'))
                bars = DATAVENDOR.MKLINE.get_kline(day, with_ret=with_ret)
                for expr in missing:
                    daily[expr] = DATAVENDOR.MKLINE.inday_corr_from_bars(bars, **specs[expr])
                del bars
            finally:
                # Only the small per-stock results need to survive this day.
                DATAVENDOR.MKLINE.clear_all()
    token = _daily_summaries.set(summaries)
    try:
        yield
    finally:
        _daily_summaries.reset(token)


def _daily_values(date, n_day, expression):
    dates = DATAVENDOR.CALENDAR.trailing(date, n_day, 'td')
    summaries = _daily_summaries.get()
    if summaries is not None:
        return [summaries[int(d)][expression] for d in dates]
    args = eval_corr_expression(expression)
    return [DATAVENDOR.MKLINE.get_inday_corr(d, **args) for d in dates]


def inday_corr_avg(date : int , n_day : int , expression : str):
    dfs = _daily_values(date, n_day, expression)
    df = pl.concat(dfs).group_by('secid').agg(pl.col('value').mean().alias('value')).\
        to_pandas().set_index('secid')['value'].sort_index()
    return df

def inday_corr_std(date : int , n_day : int , expression : str):
    dfs = _daily_values(date, n_day, expression)
    df = pl.concat(dfs).group_by('secid').agg(pl.col('value').std().alias('value')).\
        to_pandas().set_index('secid')['value'].sort_index()
    return df

class inday_mkt_beta(HfCorrelationFactor):
    init_date = 20110101
    description = '20日日内beta均值'
    daily_expression = 'beta'

    def calc_factor(self, date: int):
        return inday_corr_avg(date, WINDOW, self.daily_expression)
    
class inday_mkt_corr(HfCorrelationFactor):
    init_date = 20110101
    description = '20日日内量价相关性均值'
    daily_expression = 'corr'

    def calc_factor(self, date: int):
        return inday_corr_avg(date, WINDOW, self.daily_expression)
    
class inday_ret_autocorr(HfCorrelationFactor):
    init_date = 20110101
    description = '20日日内收益率自相关系数均值'
    daily_expression = 'ret_autocorr'

    def calc_factor(self, date: int):
        return inday_corr_avg(date, WINDOW, self.daily_expression)
    
class inday_vol_ret1_corr(HfCorrelationFactor):
    init_date = 20110101
    description = '20日日内波动价相关性均值'
    daily_expression = 'vol_ret1'

    def calc_factor(self, date: int):
        return inday_corr_avg(date, WINDOW, self.daily_expression)
    
class inday_vol_vwap_corr(HfCorrelationFactor):
    init_date = 20110101
    description = '20日日内波动价相关性均值'
    daily_expression = 'vol_vwap'

    def calc_factor(self, date: int):
        return inday_corr_avg(date, WINDOW, self.daily_expression)
    
class inday_vol_autocorr(HfCorrelationFactor):
    init_date = 20110101
    description = '20日日内成交量自相关系数均值'
    daily_expression = 'vol_autocorr'

    def calc_factor(self, date: int):
        return inday_corr_avg(date, WINDOW, self.daily_expression)
    
class inday_mkt_beta_std(HfCorrelationFactor):
    init_date = 20110101
    description = '20日日内beta标准差'
    daily_expression = 'beta'

    def calc_factor(self, date: int):
        return inday_corr_std(date, WINDOW, self.daily_expression)
    
class inday_mkt_corr_std(HfCorrelationFactor):
    init_date = 20110101
    description = '20日日内量价相关性标准差'
    daily_expression = 'corr'

    def calc_factor(self, date: int):
        return inday_corr_std(date, WINDOW, self.daily_expression)
    
class inday_ret_autocorr_std(HfCorrelationFactor):
    init_date = 20110101
    description = '20日日内收益率自相关系数标准差'
    daily_expression = 'ret_autocorr'

    def calc_factor(self, date: int):
        return inday_corr_std(date, WINDOW, self.daily_expression)
    
class inday_vol_ret1_corr_std(HfCorrelationFactor):
    init_date = 20110101
    description = '20日日内波动价相关性标准差'
    daily_expression = 'vol_ret1'

    def calc_factor(self, date: int):
        return inday_corr_std(date, WINDOW, self.daily_expression)
    
class inday_vol_vwap_corr_std(HfCorrelationFactor):
    init_date = 20110101
    description = '20日日内波动价相关性标准差'
    daily_expression = 'vol_vwap'

    def calc_factor(self, date: int):
        return inday_corr_std(date, WINDOW, self.daily_expression)
    
class inday_vol_autocorr_std(HfCorrelationFactor):
    init_date = 20110101
    description = '20日日内成交量自相关系数标准差'
    daily_expression = 'vol_autocorr'

    def calc_factor(self, date: int):
        return inday_corr_std(date, WINDOW, self.daily_expression)
    
