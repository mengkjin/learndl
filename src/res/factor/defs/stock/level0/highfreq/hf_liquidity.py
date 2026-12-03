"""
High frequency liquidity factors for stock level0
"""
from __future__ import annotations
import pandas as pd
import polars as pl

from typing import Literal , TypeAlias
from collections.abc import Callable

from src.data import DATAVENDOR
from src.shared.numeric.ratios import positive_ratio
from src.res.factor.calculator import HfLiquidityFactor

__all__ = [
    'inday_smart_money' , 'inday_stupid_money' , 
    'inday_vol_utd' , 'inday_vol_coefvar' , 
    'inday_vol_end15min' , 'inday_vol_st5min' , 
    'inday_volpct_phigh' , 'inday_volpct_plow' , 
    'inday_volpct_devhigh' , 
    'vol_high_std' ,
]

AggType : TypeAlias = Literal['avg' , 'std' , 'cv' , 'max']

def trailing(date , func : Callable[[int] , pl.DataFrame] , agg : AggType , window : int = 20):
    dates = DATAVENDOR.CALENDAR.trailing(date , window , 'td')
    df = pl.concat([func(date) for date in dates])
    grp = df.group_by('secid')
    if agg == 'avg':
        df = grp.agg(pl.col('value').mean().alias('value'))
    elif agg == 'std':
        df = grp.agg(pl.col('value').std().alias('value'))
    elif agg == 'cv':
        df = grp.agg((positive_ratio(pl.col('value').std(), pl.col('value').mean())).alias('value'))
    elif agg == 'max':
        df = grp.agg(pl.col('value').max().alias('value'))
    else:
        raise ValueError(f'Invalid agg method: {agg}')
    return df.to_pandas().set_index('secid')['value'].sort_index()

class inday_smart_money(HfLiquidityFactor):
    init_date = 20110101
    description = '20日日内聪明钱因子,下一分钟收益大于日内分钟收益率90%分位数的成交量占比'

    def calc_factor(self, date: int):
        def inday_pct(date : int):
            df = DATAVENDOR.MKLINE.get_kline(date)
            day_vol = df.group_by('secid').agg(pl.sum('volume').alias('day_value'))
            seg_vol = df.with_columns(
                pl.col('close').pct_change().shift(-1).rank(method = 'ordinal').over('secid').alias('next_ret')
            ).with_columns(
                (positive_ratio(pl.col('next_ret'), pl.col('next_ret').max()) >= 0.9).over('secid').alias('smart_money')
            ).filter(pl.col('smart_money') == 1).group_by('secid').agg(pl.sum('volume').alias('seg_value'))
            df = day_vol.join(seg_vol , on = ['secid'] , how = 'left').with_columns(
                (positive_ratio(pl.col('seg_value'), pl.col('day_value'))).alias('value'))
            return df.select(['secid' , 'value'])
        return trailing(date , inday_pct , 'avg' , 20)
    
class inday_stupid_money(HfLiquidityFactor):
    init_date = 20110101
    description = '20日日内傻钱因子,下一分钟收益小于日内分钟收益率10%分位数的成交量占比'

    def calc_factor(self, date: int):
        def inday_pct(date : int):
            df = DATAVENDOR.MKLINE.get_kline(date)
            day_vol = df.group_by('secid').agg(pl.sum('volume').alias('day_value'))
            seg_vol = df.with_columns(
                pl.col('close').pct_change().shift(-1).rank(method = 'ordinal').over('secid').alias('next_ret')
            ).with_columns(
                (positive_ratio(pl.col('next_ret'), pl.col('next_ret').max()) <= 0.1).over('secid').alias('stupid_money')
            ).filter(pl.col('stupid_money') == 1).group_by('secid').agg(pl.sum('volume').alias('seg_value'))
            df = day_vol.join(seg_vol , on = ['secid'] , how = 'left').with_columns(
                (positive_ratio(pl.col('seg_value'), pl.col('day_value'))).alias('value'))
            return df.select(['secid' , 'value'])
        return trailing(date , inday_pct , 'avg' , 20)
    
class inday_vol_utd(HfLiquidityFactor):
    init_date = 20110101
    description = '20日换手率分布因子'

    def calc_factor(self, date: int):
        def inday_std(date : int):
            df = DATAVENDOR.MKLINE.get_kline(date)
            df = df.group_by('secid').agg(pl.std('volume').alias('value'))
            return df
        return trailing(date , inday_std , 'cv' , 20)
    
class inday_vol_coefvar(HfLiquidityFactor):
    init_date = 20110101
    description = '20日变异数比率因子'

    def calc_factor(self, date: int):
        def inday_cv(date : int):
            df = DATAVENDOR.MKLINE.get_kline(date)
            df = df.group_by('secid').agg((positive_ratio(pl.std('volume'), pl.mean('volume'))).alias('value'))
            return df
        return trailing(date , inday_cv , 'avg' , 20)
    
class inday_vol_end15min(HfLiquidityFactor):
    init_date = 20110101
    description = '20日日内尾盘成交占比,尾盘15分钟成交量占比'

    def calc_factor(self, date: int):
        def inday_pct(date : int):
            df = DATAVENDOR.MKLINE.get_kline(date)
            min_thres = 225. if max(df['minute']) > 200. else 45.
            day_vol = df.group_by('secid').agg(pl.sum('volume').alias('day_value'))
            seg_vol = df.filter(pl.col('minute') >= min_thres).group_by('secid').agg(pl.sum('volume').alias('seg_value'))
            df = day_vol.join(seg_vol , on = ['secid'] , how = 'left').with_columns(
                (positive_ratio(pl.col('seg_value'), pl.col('day_value'))).alias('value'))
            return df.select(['secid' , 'value'])
        return trailing(date , inday_pct , 'avg' , 20)
    
class inday_vol_st5min(HfLiquidityFactor):
    init_date = 20110101
    description = '20日日内开盘成交占比,开盘5分钟成交量占比'

    def calc_factor(self, date: int):
        def inday_pct(date : int):
            df = DATAVENDOR.MKLINE.get_kline(date)
            min_thres = 5. if max(df['minute']) > 200 else 1.
            day_vol = df.group_by('secid').agg(pl.sum('volume').alias('day_value'))
            seg_vol = df.filter(pl.col('minute') < min_thres).group_by('secid').agg(pl.sum('volume').alias('seg_value'))
            df = day_vol.join(seg_vol , on = ['secid'] , how = 'left').with_columns(
                (positive_ratio(pl.col('seg_value'), pl.col('day_value'))).alias('value'))
            return df.select(['secid' , 'value'])
        return trailing(date , inday_pct , 'avg' , 20)
    
class inday_volpct_phigh(HfLiquidityFactor):
    init_date = 20110101
    description = '20日日内高价格成交占比,高价格成交量占比'

    def calc_factor(self, date: int):
        def inday_pct(date : int):
            df = DATAVENDOR.MKLINE.get_kline(date)
            day_vol = df.group_by('secid').agg(pl.sum('volume').alias('day_value'))
            seg_vol = df.with_columns(
                (pl.col('volume').rank(method = 'ordinal') / pl.col('volume').count() >= 0.9).over('secid').alias('flag')
            ).filter(pl.col('flag') == 1).group_by('secid').agg(pl.sum('volume').alias('seg_value'))
            df = day_vol.join(seg_vol , on = ['secid'] , how = 'left').with_columns(
                (positive_ratio(pl.col('seg_value'), pl.col('day_value'))).alias('value'))
            return df.select(['secid' , 'value'])
        return trailing(date , inday_pct , 'avg' , 20)
    
class inday_volpct_plow(HfLiquidityFactor):
    init_date = 20110101
    description = '20日日内低价格成交占比,低价格成交量占比'

    def calc_factor(self, date: int):
        def inday_pct(date : int):
            df = DATAVENDOR.MKLINE.get_kline(date)
            day_vol = df.group_by('secid').agg(pl.sum('volume').alias('day_value'))
            seg_vol = df.with_columns(
                (pl.col('volume').rank(method = 'ordinal') / pl.col('volume').count() <= 0.1).over('secid').alias('flag')
            ).filter(pl.col('flag') == 1).group_by('secid').agg(pl.sum('volume').alias('seg_value'))
            df = day_vol.join(seg_vol , on = ['secid'] , how = 'left').with_columns(
                (positive_ratio(pl.col('seg_value'), pl.col('day_value'))).alias('value'))
            return df.select(['secid' , 'value'])
        return trailing(date , inday_pct , 'avg' , 20)
    
class inday_volpct_devhigh(HfLiquidityFactor):
    init_date = 20110101
    description = '20日日内高价格波动成交占比,高价格波动成交量占比'

    def calc_factor(self, date: int):
        def inday_pct(date : int):
            df = DATAVENDOR.MKLINE.get_kline(date)
            day_vol = df.group_by('secid').agg(pl.sum('volume').alias('day_value'))
            seg_vol = df.with_columns(
                pl.col('close').diff().abs().over('secid').alias('vol_dev')
            ).with_columns(
                (positive_ratio(pl.col('vol_dev'), pl.col('vol_dev').max()) >= 0.9).over('secid').alias('flag')
            ).filter(pl.col('flag') == 1).group_by('secid').agg(pl.sum('volume').alias('seg_value'))
            df = day_vol.join(seg_vol , on = ['secid'] , how = 'left').with_columns(
                (positive_ratio(pl.col('seg_value'), pl.col('day_value'))).alias('value'))
            return df.select(['secid' , 'value'])
        return trailing(date , inday_pct , 'avg' , 20)
    
class vol_high_std(HfLiquidityFactor):
    init_date = 20110101
    description = '20日高波动交易日成交量占比,高波动交易日成交量占比'

    def calc_factor(self, date: int):
        dates = DATAVENDOR.CALENDAR.trailing(date , 20 , 'td')
        def ret_std(date : int):
            df = DATAVENDOR.MKLINE.get_kline(date ,  with_ret = True)
            df = df.group_by('secid').agg(
                pl.col('ret').std().alias('std') ,
                pl.lit(date).alias('date')
            )
            return df.select('secid' , 'date' , 'std')
        df = pl.concat([ret_std(date) for date in dates])
        df = df.with_columns(
            pl.col('std').rank().over('secid').alias('top_std')
        ).with_columns((pl.col('top_std') > 15.0).alias('flag'))
        df = df.to_pandas().set_index('secid')
        day_vols = DATAVENDOR.TRADE.get_volumes(min(dates) , date , pivot = False , mask = False)
        df = df.merge(day_vols , on = ['secid' , 'date'] , how = 'inner')
        
        hvol_v = df.query('flag == 1').groupby('secid')['volume'].sum()
        all_v = df.groupby('secid')['volume'].sum()
        assert isinstance(hvol_v , pd.Series) , f'hvol_v must be a pandas series, but got {type(hvol_v)}'
        assert isinstance(all_v , pd.Series) , f'all_v must be a pandas series, but got {type(all_v)}'
        return hvol_v / all_v.where(all_v.gt(0))
