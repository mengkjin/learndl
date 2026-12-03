"""
Dynamic valuation factors for stock level0
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from src.data import DATAVENDOR
from src.res.factor.calculator import ValueFactor

from .valuation_static import DenominatorType, _valuation_panel

__all__ = [
    'btop_stability' ,
    'dtop_stability' ,
    'etop_stability' ,
    'stop_stability'
]

def calc_stability(ratio: pd.DataFrame) -> pd.Series:
    ratio = ratio.where(np.isfinite(ratio))
    scale = ratio.std()
    varied = ratio.max().gt(ratio.min())
    return (ratio.mean() / scale.where(varied & scale.gt(0))).where(ratio.count().gt(12))


def valuation_stability(numerator: str, date: int, denominator: DenominatorType = 'mv'):
    return calc_stability(_valuation_panel(numerator, denominator, date, 3, 21))


class btop_stability(ValueFactor):
    init_date = 20110101
    description = 'BP稳定性,均值除标准差'
    
    def calc_factor(self, date: int):
        return valuation_stability('equ@qtr' , date)

class dtop_stability(ValueFactor):
    init_date = 20110101
    description = 'DP稳定性,均值除标准差'
    
    def calc_factor(self, date: int):
        start , end = DATAVENDOR.CALENDAR.td_start_end(date , 3 , 'y')
        dv_ttm = DATAVENDOR.TRADE.get_specific_data(
            start , end , 'val' , 'dv_ttm' , pivot = True , date_step = 21
        )
        return calc_stability(dv_ttm)

class etop_stability(ValueFactor):
    init_date = 20110101
    description = 'ETOP稳定性,均值除标准差'
    
    def calc_factor(self, date: int):
        return valuation_stability('npro@qtr' , date)
    
class stop_stability(ValueFactor):    
    init_date = 20110101
    description = 'STOP稳定性,均值除标准差'
    
    def calc_factor(self, date: int):
        return valuation_stability('sales@qtr' , date)
    
class cfev_stability(ValueFactor):
    init_date = 20110101
    description = 'CFEV稳定性,均值除标准差'
    
    def calc_factor(self, date: int):
        return valuation_stability('ncfo@qtr', date, denominator='ev')
