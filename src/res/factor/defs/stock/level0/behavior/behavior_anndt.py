"""
Anndt factors for the project
"""
from __future__ import annotations
import pandas as pd

from src.proj import CALENDAR
from src.data import DATAVENDOR
from src.res.factor.calculator import MomentumFactor


__all__ = ['anndt_phigh' , 'mom_aog' , 'mom_aaa']

def date_min_max(date_col : pd.Series):
    return date_col.min() , date_col.max()

class anndt_phigh(MomentumFactor):
    init_date = 20110101
    description = '公告日最高价距离'
    
    def calc_factor(self, date: int):
        ann_dt = DATAVENDOR.IS.get_ann_dt(date , 1 , within_days=365).reset_index().set_index('secid')
        ann_dt['date'] = ann_dt['td_forward']
        start , end = date_min_max(ann_dt['date'])
        
        quotes = DATAVENDOR.TRADE.get_quotes(start , end , ['close' , 'high'] , pivot = False)
        ann_dt_perf = ann_dt.reset_index().merge(quotes.reset_index(), on=['secid', 'date'])
        ann_dt_perf['phigh'] = ann_dt_perf['close'] / ann_dt_perf['high'] - 1
        return ann_dt_perf.set_index('secid')['phigh']
    
def _after_announcement(date: int, sessions: int) -> pd.Series:
    """Require the complete forward window by the factor observation date."""
    announced = DATAVENDOR.IS.get_ann_dt(date, 1, within_days=365).reset_index()
    last = CALENDAR.offset(announced.td_backward, sessions, 'td')
    visible = announced.loc[last <= date]
    if visible.empty:
        return pd.Series(dtype=float, index=pd.Index([], name='secid'))
    rows = pd.concat([visible[['secid']].assign(date=CALENDAR.offset(visible.td_backward, i, 'td'))
                      for i in range(1, sessions + 1)])
    quotes = DATAVENDOR.RISK.get_exret(int(rows.date.min()), int(rows.date.max()), pivot=False)
    matched = rows.merge(quotes.reset_index(), on=['secid', 'date'], validate='many_to_one')
    return matched.groupby('secid').resid.sum(min_count=sessions)


class mom_aog(MomentumFactor):
    init_date = 20110101
    description = '公告日次日超额收益'

    def calc_factor(self, date: int):
        return _after_announcement(date, 1)


class mom_aaa(MomentumFactor):
    init_date = 20110101
    description = '公告日后3日超额收益'

    def calc_factor(self, date: int):
        return _after_announcement(date, 3)
