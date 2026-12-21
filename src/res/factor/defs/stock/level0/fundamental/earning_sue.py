"""
SUE factors for the project
"""
from __future__ import annotations
import numpy as np
import statsmodels.api as sm
import polars as pl

from src.data import DATAVENDOR
from src.data.loader.financial_data import mask_unresolved_latest
from src.shared.numeric.ratios import positive_ratio
from src.res.factor.calculator import EarningFactor


__all__ = [
    'sue_gp' , 'sue_gp_reg' ,
    'sue_npro' , 'sue_npro_reg' ,
    'sue_op' , 'sue_op_reg' ,
    'sue_tp' , 'sue_tp_reg' ,
    'sue_sales' , 'sue_sales_reg' ,
    'sue_tax' , 'sue_tax_reg'
]

def sue(expression: str , date: int , **kwargs):
    data = DATAVENDOR.get_fin_hist(expression , date , 8 , pivot = False ,**kwargs).iloc[:,0]
    grp = data.groupby('secid')
    scale = grp.std()
    zscore = (grp.last() - grp.mean()) / scale.where(scale.gt(0) & grp.max().gt(grp.min()))
    return mask_unresolved_latest(zscore, data)

def sue_reg(expression: str , date: int , n_last : int = 8 , **kwargs):
    def _last_resid(args) -> float:
        y = args[0].to_numpy()
        if len(y) < 2:
            return np.nan
        x = np.arange(1, len(y) + 1)
        try:
            return sm.OLS(y, sm.add_constant(x)).fit().resid[-1]
        except Exception:
            return np.nan
    
    y_var = DATAVENDOR.get_fin_hist(expression , date , n_last , pivot = False ,**kwargs).iloc[:,0]
    y_name = str(y_var.name)
    df = pl.from_pandas(y_var.to_frame() , include_index=True)
    value = pl.col(y_name)
    scale = value.std().over('secid')
    varied = (value.max() > value.min()).over('secid')
    df = df.with_columns(pl.when(varied).then(
        positive_ratio(value - value.mean().over('secid'), scale)).alias(y_name)).drop_nulls(y_name)

    df = df.sort(['secid','end_date']).group_by('secid', maintain_order=True).\
        agg(pl.map_groups(exprs=[y_name], function=_last_resid, return_dtype=pl.Float64 , returns_scalar=True)).\
            to_pandas().set_index('secid').iloc[:,0]
    return mask_unresolved_latest(df, y_var)

class sue_gp(EarningFactor):
    init_date = 20110101
    description = '预期外毛利润'
    
    def calc_factor(self, date: int):
        return sue('gp@qtr' , date)

class sue_gp_reg(EarningFactor):
    init_date = 20110101
    description = '预期外毛利润-带截距回归'
    
    def calc_factor(self, date: int):
        return sue_reg('gp@qtr' , date)

class sue_npro(EarningFactor):
    update_step = 1
    init_date = 20110101
    description = '预期外归母净利润'
    
    def calc_factor(self, date: int):
        return sue('npro@qtr' , date)

class sue_npro_reg(EarningFactor):
    init_date = 20110101
    description = '预期外归母净利润-带截距回归'
    
    def calc_factor(self, date: int):
        return sue_reg('npro@qtr' , date)

class sue_op(EarningFactor):
    init_date = 20110101
    description = '预期外营业利润'
    
    def calc_factor(self, date: int):
        return sue('oper_np@qtr' , date)

class sue_op_reg(EarningFactor):
    init_date = 20110101
    description = '预期外营业利润-带截距回归'
    
    def calc_factor(self, date: int):
        return sue_reg('oper_np@qtr' , date)

class sue_tp(EarningFactor):
    init_date = 20110101
    description = '预期外利润总额'
    
    def calc_factor(self, date: int):
        return sue('total_np@qtr' , date)

class sue_tp_reg(EarningFactor):
    init_date = 20110101
    description = '预期外利润总额-带截距回归'
    
    def calc_factor(self, date: int):
        return sue_reg('total_np@qtr' , date)

class sue_sales(EarningFactor):
    update_step = 1
    init_date = 20110101
    description = '预期外营业收入'
    
    def calc_factor(self, date: int):
        return sue('sales@qtr' , date)

class sue_sales_reg(EarningFactor):
    init_date = 20110101
    description = '预期外营业收入-带截距回归'
    
    def calc_factor(self, date: int):
        return sue_reg('sales@qtr' , date)

class sue_tax(EarningFactor):
    init_date = 20110101
    description = '预期外所得税'
    
    def calc_factor(self, date: int):
        return sue('tax@qtr' , date)

class sue_tax_reg(EarningFactor):
    init_date = 20110101
    description = '预期外所得税-带截距回归'
    
    def calc_factor(self, date: int):
        return sue_reg('tax@qtr' , date)
