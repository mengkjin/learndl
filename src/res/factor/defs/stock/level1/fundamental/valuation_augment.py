"""
Valuation augment factors for stock level1
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from src.data import DATAVENDOR
from src.data.loader.financial_data import financial_disclosure_blocked, uses_strict_financial_history
from src.shared.numeric.transform import winsorize , standard_normal

from src.res.factor.calculator import ValueFactor
from src.res.factor.defs.stock.level0.fundamental.valuation_static import (btop , btop_rank3y , etop , etop_rank3y , cfev , cfev_rank3y)
from src.res.factor.defs.stock.level0.fundamental.valuation_dynamic import btop_stability , etop_stability , cfev_stability

__all__ = [
    'btop_augment' , 'etop_augment' , 'cfev_augment' , 'valuation_augment'
]

def btop_augment_range(date : int):
    bp_raw = btop.EvalSeries(date)

    fixed_asset_ratio  = DATAVENDOR.get_fin_latest('bs@fix_assets@qtr / ta@qtr' , date)
    capital_intensity  = DATAVENDOR.get_fin_latest('ta@qtr / sales@qtr' , date)
    liability_ratio    = DATAVENDOR.get_fin_latest('liab@qtr / ta@qtr' , date)
    inventory_turnover = -DATAVENDOR.get_fin_latest('sales@qtr / bs@inventories@qtr' , date)

    # score = lambda x : x.rank(pct = True)
    heavy_asset = pd.concat([fixed_asset_ratio , capital_intensity , liability_ratio , inventory_turnover] , axis = 1)
    heavy_asset = heavy_asset.rank(pct = True).mean(axis = 1)
    assert isinstance(heavy_asset , pd.Series) , f'heavy_asset must be a pandas series, but got {type(heavy_asset)}'
    heavy_asset = heavy_asset.rename('heavy_asset').rank(pct = True).reindex(bp_raw.index)

    bp_range = (bp_raw < 1 / 0.8) & (heavy_asset >= 0.5)
    return bp_range

def etop_augment_range(date : int):
    if not uses_strict_financial_history():
        limits = {'dedt': 0., 'npro': 0., 'total_np': 0., 'sales': 3e8}
        values = {}
        blocked = []
        for field in limits:
            history = DATAVENDOR.get_fin_hist(f'{field}@ttm', date, 9)
            values[field] = history.iloc[:, 0]
            blocked.append(financial_disclosure_blocked(history))
        frame = pd.DataFrame(values)
        if frame.empty:
            return pd.Series(dtype=bool, name='eligible').rename_axis('secid')
        # Real and estimated values use the same period grid. A short history
        # is valid when four complete quarters remain in the nine-quarter span.
        periods = frame.index.get_level_values('end_date')
        ordinal = periods // 10000 * 4 + periods % 10000 // 300
        latest = pd.Series(ordinal, index=frame.index).groupby(level='secid').transform('max')
        window = ordinal >= latest.to_numpy() - 8
        frame = frame.loc[window]
        finite = pd.DataFrame(np.isfinite(frame.to_numpy(dtype=float)), index=frame.index, columns=frame.columns)
        complete = finite.all(axis=1).groupby(level='secid').sum()
        fails = (frame.lt(pd.Series(limits)) | np.isinf(frame)).any(axis=1)
        protected = pd.concat(blocked, axis=1).reindex(frame.index).eq(True).any(axis=1)
        return (complete.ge(4) & ~(fails | protected).groupby(level='secid').any()).rename('eligible')

    # The live legacy replay keeps its original value and scope contract.
    dedt = (DATAVENDOR.get_fin_hist('dedt@ttm' , date , 9) >= 0).groupby('secid').all()
    npro = (DATAVENDOR.get_fin_hist('npro@ttm' , date , 9) >= 0).groupby('secid').all()
    total_np = (DATAVENDOR.get_fin_hist('total_np@ttm' , date , 9) >= 0).groupby('secid').all()
    sales = (DATAVENDOR.get_fin_hist('sales@ttm' , date , 9) >= 3e8).groupby('secid').all()

    ep_range = pd.concat([dedt , npro , total_np , sales] , axis = 1).all(axis = 1)

    return ep_range

def cfev_augment_range(date : int):
    val = cfev.EvalSeries(date)
    cf_range = (val > 0)
    return cf_range

class btop_augment(ValueFactor):
    init_date = 20110101
    description = 'btop增强因子'
    
    def calc_factor(self, date: int):
        x_range = btop_augment_range(date)
        vals = [btop.EvalSeries(date) , btop_rank3y.EvalSeries(date) , btop_stability.EvalSeries(date)]
        v = pd.concat([standard_normal(winsorize(val.where(x_range , np.nan))) for val in vals] , axis = 1).mean(axis = 1)
        return v
    
class etop_augment(ValueFactor):
    init_date = 20110101
    description = 'etop增强因子'
    
    def calc_factor(self, date: int):
        x_range = etop_augment_range(date)
        vals = [etop.EvalSeries(date) , etop_rank3y.EvalSeries(date) , etop_stability.EvalSeries(date)]
        v = pd.concat([standard_normal(winsorize(val.where(x_range , np.nan))) for val in vals] , axis = 1).mean(axis = 1)
        return v
    
class cfev_augment(ValueFactor):
    init_date = 20110101
    description = 'cfev增强因子'
    
    def calc_factor(self, date: int):
        x_range = cfev_augment_range(date)
        vals = [cfev.EvalSeries(date) , cfev_rank3y.EvalSeries(date) , cfev_stability.EvalSeries(date)]
        v = pd.concat([standard_normal(winsorize(val.where(x_range , np.nan))) for val in vals] , axis = 1).mean(axis = 1)
        return v
    
class valuation_augment(ValueFactor):
    init_date = 20110101
    description = '估值增强因子'
    
    def calc_factor(self, date: int):
        bp  = btop_augment.EvalSeries(date)
        ep  = etop_augment.EvalSeries(date)
        cfp = cfev_augment.EvalSeries(date)
        if any(f.empty or f.isna().all() for f in [bp , ep , cfp]): 
            return pd.Series()
        v = pd.concat([standard_normal(winsorize(calc)) for calc in [bp , ep , cfp]] , axis = 1).mean(axis = 1)
        return v
