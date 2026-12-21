"""
Momentum classic factors for stock level0
"""
from __future__ import annotations
from typing import Literal , TypeAlias
from src.data import DATAVENDOR
from src.res.factor.calculator import MomentumFactor



__all__ = [
    'mom_1m' , 'mom_2m' , 'mom_3m' , 'mom_6m' , 'mom_12m' , 'mom_12m_1m' , 
    'mom_1m_intraday' , 'mom_1m_overnight' , 'mom_new1m'
]

ReturnType : TypeAlias = Literal['close' , 'overnight' , 'intraday']

def mom_classic(date , n_months : int , lag_months : int = 0 , return_type : ReturnType = 'close'):
    start , end = DATAVENDOR.CALENDAR.td_start_end(date , n_months , 'm' , lag_months)
    rets = DATAVENDOR.TRADE.get_returns(start , end , return_type = return_type , mask = True)
    mom = (rets + 1).prod() - 1
    return mom

class mom_1m(MomentumFactor):
    update_step = 1
    init_date = 20110101
    description = '1个月动量因子'

    def calc_factor(self , date : int):
        return mom_classic(date , 1)
    
class mom_2m(MomentumFactor):
    init_date = 20110101
    description = '2个月动量因子'

    def calc_factor(self , date : int):
        return mom_classic(date , 2)
    
class mom_3m(MomentumFactor):
    update_step = 1
    init_date = 20110101
    description = '3个月动量因子'

    def calc_factor(self , date : int):
        return mom_classic(date , 3)

class mom_6m(MomentumFactor):
    init_date = 20110101
    description = '6个月动量因子'

    def calc_factor(self , date : int):
        return mom_classic(date , 6)
    
class mom_12m(MomentumFactor):
    init_date = 20110101
    description = '12个月动量因子'

    def calc_factor(self , date : int):
        return mom_classic(date , 12)

class mom_12m_1m(MomentumFactor):
    init_date = 20110101
    description = '12个月动量因子(间隔1月)'

    def calc_factor(self , date : int):
        return mom_classic(date , 12 , 1)
    
class mom_1m_intraday(MomentumFactor):
    init_date = 20110101
    description = '1个月日内动量因子'

    def calc_factor(self , date : int):
        return mom_classic(date , 1 , return_type='intraday')
    
class mom_1m_overnight(MomentumFactor):
    init_date = 20110101
    description = '1个月日间动量因子'

    def calc_factor(self , date : int):
        return mom_classic(date , 1 , return_type='overnight')

class mom_new1m(MomentumFactor):
    init_date = 20110101
    description = '1个月日内-日间合成因子'

    def calc_factor(self , date : int):
        start , end = DATAVENDOR.CALENDAR.td_start_end(date , 1 , 'm' , 0)
        rets_intraday = DATAVENDOR.TRADE.get_returns(start , end , return_type = 'intraday' , mask = True)
        rets_overnight = DATAVENDOR.TRADE.get_returns(start , end , return_type = 'overnight' , mask = True)

        mom = rets_intraday.rank(axis = 1 , pct = True) - rets_overnight.rank(axis = 1 , pct = True)
        return mom.sum()