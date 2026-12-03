"""
Growth acceleration factors for stock level0
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from src.data import DATAVENDOR
from src.data.loader.financial_data import mask_unresolved_latest
from src.res.factor.calculator import GrowthFactor


__all__ = [
    'eps_acce' , 'sales_acce' , 'gp_acce' , 'npro_acce' , 'dedt_acce' , 
    'tax_acce' , 'roe_acce' , 'gp_margin_acce' , 'oper_margin_acce' , 'net_margin_acce' ,
    'eps_accv' , 'sales_accv' , 'gp_accv' , 'npro_accv' , 'dedt_accv' , 
    'tax_accv' , 'roe_accv' , 'gp_margin_accv' , 'oper_margin_accv' , 'net_margin_accv'
]

def calc_acce(data : pd.DataFrame | pd.Series):
    if isinstance(data , pd.Series): 
        data = data.to_frame()
    group = data.groupby('secid')
    prior = group.shift(4)
    shifted_prior = group.shift(5)
    delta1 = (data - prior) / prior.abs().where(prior.ne(0))
    delta2 = (group.shift(1) - shifted_prior) / shifted_prior.abs().where(shifted_prior.ne(0))
    effective = data.groupby('secid').size() > 6
    df = (delta1 - delta2).groupby('secid').last().where(effective , np.nan).iloc[:,0]
    return mask_unresolved_latest(df, data)

def calc_accv(data : pd.DataFrame | pd.Series):
    if isinstance(data , pd.Series): 
        data = data.to_frame()
    data1 = data.groupby('secid').tail(8)
    data2 = data.groupby('secid').shift(1).groupby('secid').tail(8)
    group1 = data1.groupby('secid')
    group2 = data2.groupby('secid')
    scale1, scale2 = group1.std(), group2.std()
    delta1 = (data1 - group1.shift(4)) / scale1.where(scale1.gt(0) & group1.max().gt(group1.min()))
    delta2 = (data2 - group2.shift(4)) / scale2.where(scale2.gt(0) & group2.max().gt(group2.min()))
    effective = data.groupby('secid').size() > 6
    df = (delta1 - delta2).groupby('secid').last().where(effective , np.nan).iloc[:,0]
    return mask_unresolved_latest(df, data)

def get_acce(expression : str , date : int):
    data = DATAVENDOR.get_fin_hist(expression , date , 10)
    return calc_acce(data)

def get_accv(expression : str , date : int):
    data = DATAVENDOR.get_fin_hist(expression , date , 10)
    return calc_accv(data)

class eps_acce(GrowthFactor):
    init_date = 20110101
    description = 'TTM每股收益行业内分位数之差'
    
    def calc_factor(self, date: int):
        return get_acce('eps@ttm' , date)

class sales_acce(GrowthFactor):
    init_date = 20110101
    description = '营业收入行业内分位数之差'
    
    def calc_factor(self, date: int):
        return get_acce('sales@ttm' , date)
    
class gp_acce(GrowthFactor):
    init_date = 20110101
    description = 'TTM毛利润行业内分位数之差'
    
    def calc_factor(self, date: int):
        return get_acce('gp@ttm' , date)
    
class npro_acce(GrowthFactor):
    init_date = 20110101
    description = 'TTM归母净利润行业内分位数之差'
    
    def calc_factor(self, date: int):
        return get_acce('npro@ttm' , date)
    
class dedt_acce(GrowthFactor):
    init_date = 20110101
    description = 'TTM扣非归母净利润行业内分位数之差'
    
    def calc_factor(self, date: int):
        return get_acce('dedt@ttm' , date)
    
class tax_acce(GrowthFactor):
    init_date = 20110101
    description = '所得税行业内分位数之差'
    
    def calc_factor(self, date: int):
        return get_acce('tax@ttm' , date)

class roe_acce(GrowthFactor):
    init_date = 20110101
    description = 'TTM净资产收益率行业内分位数之差'
    
    def calc_factor(self, date: int):
        return get_acce('npro@ttm / equ@ttm' , date)
    
class gp_margin_acce(GrowthFactor):
    init_date = 20110101
    description = 'TTM毛利润率行业内分位数之差'
    
    def calc_factor(self, date: int):
        return get_acce('gp@ttm / sales@ttm' , date)

class oper_margin_acce(GrowthFactor):
    init_date = 20110101
    description = 'TTM营业利润率行业内分位数之差'
    
    def calc_factor(self, date: int):
        return get_acce('oper_np@ttm / sales@ttm' , date)

class net_margin_acce(GrowthFactor):
    init_date = 20110101
    description = 'TTM净利率行业内分位数之差'
    
    def calc_factor(self, date: int):
        return get_acce('npro@ttm / sales@ttm' , date)
    
class eps_accv(GrowthFactor):
    init_date = 20110101
    description = 'TTM每股收益行业内分位数之差'
    
    def calc_factor(self, date: int):
        return get_accv('eps@ttm' , date)

class sales_accv(GrowthFactor):
    init_date = 20110101
    description = '营业收入行业内分位数之差'
    
    def calc_factor(self, date: int):
        return get_accv('sales@ttm' , date)
    
class gp_accv(GrowthFactor):
    init_date = 20110101
    description = 'TTM毛利润行业内分位数之差'
    
    def calc_factor(self, date: int):
        return get_accv('gp@ttm' , date)
    
class npro_accv(GrowthFactor):
    init_date = 20110101
    description = 'TTM归母净利润行业内分位数之差'
    
    def calc_factor(self, date: int):
        return get_accv('npro@ttm' , date)
    
class dedt_accv(GrowthFactor):
    init_date = 20110101
    description = 'TTM扣非归母净利润行业内分位数之差'
    
    def calc_factor(self, date: int):
        return get_accv('dedt@ttm' , date)
    
class tax_accv(GrowthFactor):
    init_date = 20110101
    description = '所得税行业内分位数之差'
    
    def calc_factor(self, date: int):
        return get_accv('tax@ttm' , date)

class roe_accv(GrowthFactor):
    init_date = 20110101
    description = 'TTM净资产收益率行业内分位数之差'
    
    def calc_factor(self, date: int):
        return get_accv('npro@ttm / equ@ttm' , date)
    
class gp_margin_accv(GrowthFactor):
    init_date = 20110101
    description = 'TTM毛利润率行业内分位数之差'
    
    def calc_factor(self, date: int):
        return get_accv('gp@ttm / sales@ttm' , date)

class oper_margin_accv(GrowthFactor):
    init_date = 20110101
    description = 'TTM营业利润率行业内分位数之差'
    
    def calc_factor(self, date: int):
        return get_accv('oper_np@ttm / sales@ttm' , date)

class net_margin_accv(GrowthFactor):
    init_date = 20110101
    description = 'TTM净利率行业内分位数之差'
    
    def calc_factor(self, date: int):
        return get_accv('npro@ttm / sales@ttm' , date)