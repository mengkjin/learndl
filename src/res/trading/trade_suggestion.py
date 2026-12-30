"""
Trade suggestion class and generator
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass

from src.proj import Base

__all__ = ['TradeSuggestion']

@dataclass
class TradeSuggestion:
    secid : int
    secname : str
    direction : Base.lit.TradeDirection
    price : float
    pct : float

    def format(self):
        return f' >> Suggest {self.direction.title():>4s} {self.secid:06d} [{self.secname:^4s}] at {self.price:04.2f} ({self.pct:+02.2%})'

    @classmethod
    def generate(cls , secid : Base.intNums , d : int , direction : Base.lit.TradeDirection):
        secid = np.atleast_1d(secid)
        from src.data import DATAVENDOR

        secname = DATAVENDOR.INFO.secname(secid).tolist()
        st_secid = DATAVENDOR.INFO.get_st(d)['secid'].to_numpy()
        
        if_st = np.isin(secid , st_secid)
        if_registered = (secid >= 688000) + ((secid >= 300000) * (secid < 400000)) == 1

        pcts = np.full(len(secid) , 0.1)
        pcts[if_registered] = 0.2
        pcts[if_st] = 0.05
        
        cp = DATAVENDOR.get_cp(secid , d)
        if direction == 'buy':
            price = cp * (1 + pcts).round(2)
        else:
            price = cp * (1 - pcts).round(2)
        
        suggestions = [cls(secid[i] , secname[i] , direction , price[i] , price[i] / cp[i] - 1) for i in range(len(secid))]
        return suggestions