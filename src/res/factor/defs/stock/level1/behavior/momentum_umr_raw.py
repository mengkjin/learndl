"""
Momentum UMR raw factors for stock level1
"""
from __future__ import annotations
import pandas as pd
from src.res.factor.calculator import MomentumFactor

from src.shared.numeric.transform import lm_resid

from ._umr_inputs import RISK_FIELDS, rolling_risk, umr_inputs

__all__ = ['umr_raw_1m' , 'umr_raw_3m' , 'umr_raw_6m' , 'umr_raw_12m']

def calc_umr_raw(date: int, n_months: int, risk_window: int = 10):
    inputs = umr_inputs(date, n_months, risk_window, adjust_events=False)
    exc_rets, wgt = inputs.returns(n_months)
    n_days = len(exc_rets)
    risk_start = inputs.risk_start(n_months, risk_window, False)
    umrs: dict[str, pd.Series] = {}
    for risk_type in RISK_FIELDS:
        risks = inputs.risks(risk_type, risk_start)
        avg_risk = rolling_risk(risks, risk_window).tail(n_days)
        exc_risk = avg_risk - risks.tail(n_days)
        exc_risk = exc_risk.dropna(how = 'all')
        umr = (exc_rets.tail(exc_risk.shape[0]) * wgt[-exc_risk.shape[0]:] * exc_risk).sum(axis = 0).reindex(exc_rets.columns)
        
        umr_resid = lm_resid(umr , None , normalize = True)
        umrs[risk_type] = umr_resid
    all_umr = pd.concat(umrs.values() , axis = 1).mean(axis = 1).rename('umr_raw')
    return all_umr

class umr_raw_1m(MomentumFactor):
    init_date = 20110101
    update_step = 1
    description = '1个月统一反转因子,原始计算'
    preprocess = False
    
    def calc_factor(self, date: int):
        return calc_umr_raw(date , 1)

class umr_raw_3m(MomentumFactor):
    init_date = 20110101
    update_step = 1
    description = '3个月统一反转因子,原始计算'
    preprocess = False
    
    def calc_factor(self, date: int):
        return calc_umr_raw(date , 3)

class umr_raw_6m(MomentumFactor):
    init_date = 20110101
    update_step = 1
    description = '6个月统一反转因子,原始计算'
    preprocess = False
    
    def calc_factor(self, date: int):
        return calc_umr_raw(date , 6)

class umr_raw_12m(MomentumFactor):
    init_date = 20110101
    update_step = 1
    description = '12个月统一反转因子,原始计算'
    preprocess = False
    
    def calc_factor(self, date: int):
        return calc_umr_raw(date , 12)
