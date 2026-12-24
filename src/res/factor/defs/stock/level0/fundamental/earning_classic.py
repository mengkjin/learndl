"""
Classic earning factors for stock level0
"""

from __future__ import annotations
import pandas as pd
import polars as pl

from src.data import DATAVENDOR
from src.data.loader.financial_data import mask_unresolved_latest, strict_financial_history
from src.res.factor.calculator import EarningFactor


__all__ = [
    'npro_core_ratio' , 'gp_margin_qtr' , 'gp_margin_ttm' , 'gp_margin_zscore' ,
    'gp_ta_qtr' , 'gp_ta_ttm' , 'gp_ta_zscore' ,
    'dedt_equ_ttm' , 'dedt_sales_ttm' , 'dedt_ta_ttm' ,
    'roe_qtr' , 'roe_ttm' , 'roe_zscore' ,
    'roa_qtr' , 'roa_ttm' , 'roa_zscore' ,
    'net_margin_qtr' , 'net_margin_ttm' , 'net_margin_zscore' ,
    'cfo_sales_qtr' , 'cfo_sales_ttm' , 'cfo_sales_zscore' ,
    'cfo_ta_qtr' , 'cfo_ta_ttm' , 'cfo_ta_zscore' ,
    'oper_margin_qtr' , 'oper_margin_ttm' , 'oper_margin_zscore' ,
    'expense_sales_qtr' , 'expense_sales_ttm' , 'expense_sales_zscore' ,
    'roic_qtr' , 'roic_ttm' , 'roic_zscore' ,
    'ebit_tangible_ttm' , 
    'tax_equ_qtr' , 'tax_equ_ttm' , 'tax_equ_zscore'
]

def get_hist_zscore(expression : str , date : int):
    data = DATAVENDOR.get_fin_hist(expression , date , 12).iloc[:,0]
    grp = data.groupby('secid')
    scale = grp.std()
    zscore = (grp.last() - grp.mean()) / scale.where(scale.gt(0) & grp.max().gt(grp.min()))
    return mask_unresolved_latest(zscore, data)

def get_hist_zscore_polars(expression : str , date : int):
    data = DATAVENDOR.get_fin_hist(expression , date , 12).iloc[:,0]
    df = pl.from_pandas(data.rename('value').to_frame() , include_index=True)
    return df.group_by('secid', maintain_order=True).\
        agg((pl.col('value').last() - pl.col('value').mean()) / pl.col('value').std()).\
            to_pandas().set_index('secid').iloc[:,0]

class npro_core_ratio(EarningFactor):
    init_date = 20110101
    description = '核心净利润占比'
    
    def calc_factor(self, date: int):
        expenses = ['biz_tax_surchg', 'sell_exp', 'admin_exp', 'fin_exp', 'core_rd_exp']
        fields = ['npro', 'gp', *(f'is@{item}' for item in expenses)]
        # Align by both issuer and period. A missing expense is not evidence of zero.
        with strict_financial_history():
            snapshots = [DATAVENDOR.get_fin_hist(f'{field}@ttm', date, 1).iloc[:, 0].rename(field)
                         for field in fields]
        frame = pd.concat(snapshots, axis=1).sort_index().groupby('secid').tail(1)
        core = frame.gp - frame.iloc[:, 2:].sum(axis=1, min_count=len(expenses))
        return (core / frame.npro.where(frame.npro.ne(0))).droplevel('end_date')


class gp_margin_qtr(EarningFactor):
    init_date = 20110101
    description = '单季度毛利润除以营业收入(毛利率)'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('gp@qtr / sales@qtr' , date)
class gp_margin_ttm(EarningFactor):
    init_date = 20110101
    description = 'TTM毛利润除以营业收入(毛利率)'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('gp@ttm / sales@ttm' , date)
    
class gp_margin_zscore(EarningFactor):
    init_date = 20110101
    description = 'TTM毛利润除以营业收入(毛利率),Z-Score'
    
    def calc_factor(self, date: int):
        return get_hist_zscore('gp@ttm / sales@ttm' , date)

class gp_ta_qtr(EarningFactor):
    init_date = 20110101
    description = '单季度毛利润除以总资产'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('gp@qtr / ta@qtr' , date)

class gp_ta_ttm(EarningFactor):
    init_date = 20110101
    description = 'TTM毛利润除以总资产'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('gp@ttm / ta@ttm' , date)

class gp_ta_zscore(EarningFactor):
    init_date = 20110101
    description = '毛利润/总资产,Z-Score'

    def calc_factor(self, date: int):
        return get_hist_zscore('gp@qtr / ta@qtr' , date)
    
class dedt_equ_ttm(EarningFactor):
    init_date = 20110101
    description = 'TTM扣非归母净利润/净资产'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('dedt@ttm / equ@ttm' , date)

class dedt_sales_ttm(EarningFactor):
    init_date = 20110101
    description = 'TTM扣非归母净利润/营业收入'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('dedt@ttm / sales@ttm' , date)

class dedt_ta_ttm(EarningFactor):
    init_date = 20110101
    description = 'TTM扣非归母净利润/总资产'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('dedt@ttm / ta@ttm' , date)

class roe_qtr(EarningFactor):
    update_step = 1
    init_date = 20110101
    description = '单季度归母净利润/净资产(ROE)'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('npro@qtr / equ@qtr' , date)
class roe_ttm(EarningFactor):
    init_date = 20110101
    description = 'TTM归母净利润/净资产(ROE)'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('npro@ttm / equ@ttm' , date)

class roe_zscore(EarningFactor):
    init_date = 20110101
    description = '归母净利润/净资产,Z-Score'
    
    def calc_factor(self, date: int):
        return get_hist_zscore('npro@qtr / equ@qtr' , date)
    

class roa_qtr(EarningFactor):
    update_step = 1
    init_date = 20110101
    description = '单季度归母净利润/总资产(ROA)'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('npro@qtr / ta@qtr' , date)
    
class roa_ttm(EarningFactor):
    init_date = 20110101
    description = 'TTM归母净利润/总资产(ROA)'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('npro@ttm / ta@ttm' , date)

class roa_zscore(EarningFactor):
    init_date = 20110101
    description = 'TTM归母净利润/总资产(ROA),Z-Score'
    
    def calc_factor(self, date: int):
        return get_hist_zscore('npro@qtr / ta@qtr' , date)

class net_margin_qtr(EarningFactor):
    init_date = 20110101
    description = '单季度归母净利润/营业收入(净利率)'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('npro@qtr / sales@qtr' , date)
class net_margin_ttm(EarningFactor):
    init_date = 20110101
    description = 'TTM归母净利润/营业收入(净利率)'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('npro@ttm / sales@ttm' , date)
    
class net_margin_zscore(EarningFactor):
    init_date = 20110101
    description = 'TTM归母净利润/营业收入(净利率),Z-Score'
    
    def calc_factor(self, date: int):
        return get_hist_zscore('npro@qtr / sales@qtr' , date)

class cfo_sales_qtr(EarningFactor):
    init_date = 20110101
    description = '单季度经营活动现金流/营业收入'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('ncfo@qtr / sales@qtr' , date)
    
class cfo_sales_ttm(EarningFactor):
    init_date = 20110101
    description = 'TTM经营活动现金流/营业收入'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('ncfo@ttm / sales@ttm' , date)

class cfo_sales_zscore(EarningFactor):
    init_date = 20110101
    description = 'TTM经营活动现金流/营业收入,Z-Score'
    
    def calc_factor(self, date: int):
        return get_hist_zscore('ncfo@qtr / sales@qtr' , date)

class cfo_ta_qtr(EarningFactor):
    init_date = 20110101
    description = '单季度经营活动现金流/总资产'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('ncfo@qtr / ta@qtr' , date)

class cfo_ta_ttm(EarningFactor):
    init_date = 20110101
    description = 'TTM经营活动现金流/总资产'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('ncfo@ttm / ta@ttm' , date)
    
class cfo_ta_zscore(EarningFactor):
    init_date = 20110101
    description = 'TTM经营活动现金流/总资产,Z-Score'
    
    def calc_factor(self, date: int):
        return get_hist_zscore('ncfo@qtr / ta@qtr' , date)
    
class oper_margin_qtr(EarningFactor):
    init_date = 20110101
    description = '单季度营业利润/营业收入(营业利润率)'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('oper_np@qtr / sales@qtr' , date)
    
class oper_margin_ttm(EarningFactor):
    init_date = 20110101
    description = 'TTM营业利润/营业收入(营业利润率)'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('oper_np@ttm / sales@ttm' , date)

class oper_margin_zscore(EarningFactor):
    init_date = 20110101
    description = 'TTM营业利润/营业收入(营业利润率),Z-Score'
    
    def calc_factor(self, date: int):
        return get_hist_zscore('oper_np@qtr / sales@qtr' , date)

class expense_sales_qtr(EarningFactor):
    init_date = 20110101
    description = '单季度费用/营业收入'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('(is@sell_exp@qtr + is@admin_exp@qtr + is@fin_exp@qtr) / sales@qtr' , date)

class expense_sales_ttm(EarningFactor):
    init_date = 20110101
    description = 'TTM费用/营业收入'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('(is@sell_exp@ttm + is@admin_exp@ttm + is@fin_exp@ttm) / sales@ttm' , date)
    
class expense_sales_zscore(EarningFactor):
    init_date = 20110101
    description = 'TTM费用/营业收入,Z-Score'
    
    def calc_factor(self, date: int):
        return get_hist_zscore('(is@sell_exp@qtr + is@admin_exp@qtr + is@fin_exp@qtr) / sales@qtr' , date)

class roic_qtr(EarningFactor):
    init_date = 20110101
    description = '单季度EBIT(1-税率)/投入资本'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('roic@qtr' , date)

class roic_ttm(EarningFactor):
    init_date = 20110101
    description = 'TTM,EBIT(1-税率)/投入资本'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('roic@ttm' , date)
    
class roic_zscore(EarningFactor):
    init_date = 20110101
    description = 'TTM,EBIT(1-税率)/投入资本,Z-Score'
    
    def calc_factor(self, date: int):
        return get_hist_zscore('roic@qtr' , date)

class ebit_tangible_ttm(EarningFactor):
    init_date = 20110101
    description = 'TTM,EBIT/有形资产'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('ebit@ttm / tangible_asset@ttm' , date)
class tax_equ_qtr(EarningFactor):
    init_date = 20110101
    description = '单季度所得税/净资产'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('tax@qtr / equ@qtr' , date)
    
class tax_equ_ttm(EarningFactor):
    init_date = 20110101
    description = 'TTM所得税/净资产'
    
    def calc_factor(self, date: int):
        return DATAVENDOR.get_fin_latest('tax@ttm / equ@ttm' , date)

class tax_equ_zscore(EarningFactor):
    init_date = 20110101
    description = 'TTM所得税/净资产,Z-Score'
    
    def calc_factor(self, date: int):
        return get_hist_zscore('tax@qtr / equ@qtr' , date)
