"""
Momentum UMR new factors for stock level1
"""
from __future__ import annotations
import pandas as pd
from src.res.factor.calculator import MomentumFactor

from src.shared.numeric.transform import lm_resid
from src.shared.numeric.linalg import symmetric_orth_np

from ._umr_inputs import RISK_FIELDS, rolling_risk, umr_inputs

__all__ = ['umr_new_1m' , 'umr_new_3m' , 'umr_new_6m' , 'umr_new_12m']


def calc_umr_new(date: int, n_months: int, risk_window: int = 10):
    inputs = umr_inputs(date, n_months, risk_window, adjust_events=True)
    exc_rets, wgt = inputs.returns(n_months)
    n_days = len(exc_rets)
    p_neg_rets = ((exc_rets < 0).sum(axis=0) / n_days).rename('p_neg_rets')
    common_x = inputs.risk_exposures.reindex(exc_rets.columns).join(p_neg_rets)

    risk_start = inputs.risk_start(n_months, risk_window, True)
    disclosure = inputs.disclosure_dates
    special_dates = (disclosure.loc[disclosure['date'].gt(risk_start) & disclosure['date'].le(inputs.end)]
                     .assign(value=1).pivot_table('value', 'date', 'secid'))
    market_events = inputs.market_event_dates

    umrs: dict[str, pd.Series] = {}
    for risk_type in RISK_FIELDS:
        risks = inputs.risks(risk_type, risk_start)
        event_mask = special_dates.reindex_like(risks).notna()
        event_mask.loc[event_mask.index.isin(market_events)] = True
        risks = risks.mask(event_mask, rolling_risk(risks, risk_window, minimum=True))

        # Keep the pandas mean for the strict < 0 test used by the regression.
        _avg_risk = risks.rolling(risk_window).mean().tail(n_days)
        exc_risk = _avg_risk - risks.tail(n_days)
        exc_risk = exc_risk.dropna(how = 'all')

        p_neg_risk = ((exc_risk < 0).sum(axis = 0) / n_days).rename('p_neg_risk')
        x = common_x.join(p_neg_risk)

        umr = (exc_rets.tail(exc_risk.shape[0]) * wgt[-exc_risk.shape[0]:] * exc_risk).sum(axis = 0).reindex(exc_rets.columns)

        umr_resid = lm_resid(umr , x , normalize = True)
        umrs[risk_type] = umr_resid
    
    all_umr = pd.concat(umrs.values() , axis = 1).fillna(0)
    orth_umr = symmetric_orth_np(all_umr.to_numpy() , standardize = False).mean(axis = 1)
    df = pd.Series(lm_resid(orth_umr , None , normalize = True) , index = all_umr.index).rename('umr_new')
    return df

class umr_new_1m(MomentumFactor):
    init_date = 20110101
    update_step = 1
    description = '1个月统一反转因子,原始计算'
    preprocess = False
    type_dongfang = True
    
    def calc_factor(self, date: int):
        return calc_umr_new(date , 1)

class umr_new_3m(MomentumFactor):
    init_date = 20110101
    update_step = 1
    description = '3个月统一反转因子,原始计算'
    preprocess = False
    
    def calc_factor(self, date: int):
        return calc_umr_new(date , 3)

class umr_new_6m(MomentumFactor):
    init_date = 20110101
    update_step = 1
    description = '6个月统一反转因子,原始计算'
    preprocess = False
    
    def calc_factor(self, date: int):
        return calc_umr_new(date , 6)

class umr_new_12m(MomentumFactor):
    init_date = 20110101
    update_step = 1
    description = '12个月统一反转因子,原始计算'
    preprocess = False
    
    def calc_factor(self, date: int):
        return calc_umr_new(date , 12)
