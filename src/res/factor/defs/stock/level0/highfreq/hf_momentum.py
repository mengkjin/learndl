"""
High frequency momentum factors for stock level0
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import polars as pl

from src.data import DATAVENDOR
from src.shared.numeric.ratios import positive_ratio
from src.res.factor.calculator import HfMomentumFactor

from src.shared.numeric.transform import lm_resid

__all__ = [
    'inday_amap_orig' , 'inday_conf_persist' , 'inday_regain_conf_persist' , 'inday_high_time' ,
    'inday_incvol_mom' , 'inday_trend_avg' , 'inday_trend_std' ,
    'inday_vwap_diff_hlvol' ,
    'mom_high_volcv' ,  'mom_high_pstd' ,
]

_MIN_PM_RESIDUAL = 1e-6


def neutral_resid_pl(df : pl.DataFrame , x : str , y : str , over = 'secid'):
    valid = pl.col(x).is_finite() & pl.col(y).is_finite()
    df = df.with_columns(pl.when(valid).then(pl.col(x)).alias(x),
                         pl.when(valid).then(pl.col(y)).alias(y))
    scale = pl.col(x).std()
    df = df.with_columns(
        pl.when(scale > 0).then(pl.cov(x, y) / scale.pow(2)).over(over).alias('beta')
    ).with_columns(
        (pl.col(y) - pl.col('beta') * pl.col(x)).alias('resid')
    ).with_columns(
        pl.col('resid').mean().over(over).alias('intercept')
    ).with_columns(
        (pl.col('resid') - pl.col('intercept')).alias('resid')
    )
    return df

def _half_day_market(bars: pl.DataFrame) -> pl.DataFrame:
    # Reduce minutes in a fixed security order, then compound in time order.
    ordered = bars.select('time_flag', 'minute', 'secid', 'ret').sort(['minute', 'secid'])
    minute = ordered['minute'].to_numpy()
    half = ordered['time_flag'].to_numpy()
    ret = ordered['ret'].cast(pl.Float64).to_numpy()
    if not len(ret):
        return pl.DataFrame(schema={'time_flag': bars.schema['time_flag'], 'mkt': pl.Float64})
    starts = np.r_[0, np.flatnonzero(np.diff(minute)) + 1]
    finite = np.isfinite(ret)
    total = np.add.reduceat(np.where(finite, ret, 0), starts)
    counts = np.add.reduceat(finite.astype(int), starts)
    means = np.divide(total, counts, out=np.full(len(starts), np.nan), where=counts > 0)
    market = []
    for flag in (0, 1):
        values = means[(half[starts] == flag) & (counts > 0)]
        market.append(np.prod(1 + values) - 1 if len(values) else None)
    return pl.DataFrame({'time_flag': [0, 1], 'mkt': market},
                        schema={'time_flag': bars.schema['time_flag'], 'mkt': pl.Float64})


def _apm_signal(halves: pl.DataFrame) -> pd.Series:
    halves = neutral_resid_pl(halves.sort(['secid', 'date', 'time_flag']), 'mkt', 'ret', 'secid')
    paired = halves.filter(pl.col('time_flag') == 0).join(
        halves.filter(pl.col('time_flag') == 1), on=['secid', 'date'], how='inner'
    ).sort(['secid', 'date'])
    pm = pl.col('resid_right')
    delta = pl.col('delta')
    return (paired.with_columns(pl.when(pm.is_finite() & (pm.abs() >= _MIN_PM_RESIDUAL))
                                .then(pl.col('resid') / pm).alias('delta'))
            .group_by('secid', maintain_order=True)
            .agg(pl.when((delta.count() >= 2) & (delta.std() > 0))
                 .then(delta.mean() / delta.std() / delta.count().sqrt()).alias('apm'))
            .to_pandas().set_index('secid')['apm'])


def _apm_residual(apm: pd.Series, momentum: pd.Series) -> pd.Series:
    apm = apm.reindex(momentum.index)
    valid = np.isfinite(apm) & np.isfinite(momentum)
    if valid.sum() <= 2 or momentum[valid].nunique() < 2:
        return pd.Series(np.nan, index=momentum.index)
    return lm_resid(apm.where(valid), momentum.where(valid))


class inday_amap_orig(HfMomentumFactor):
    init_date = 20110101
    description = '20日APM因子,上下午超额收益比的标准化均值,剔除市场与20日动量'

    def calc_factor(self, date: int):
        dates = DATAVENDOR.CALENDAR.trailing(date, 20, 'td')
        quotes = DATAVENDOR.TRADE.get_returns(min(dates), date, return_type='close', pivot=False, mask=False)
        momentum = (quotes + 1).groupby('secid')['pctchange'].prod(min_count=1) - 1

        def ampm(day: int) -> pl.DataFrame:
            bars = DATAVENDOR.MKLINE.get_kline(day)
            if bars.is_empty():
                return pl.DataFrame(schema={'secid': pl.Int64, 'time_flag': pl.Int32, 'date': pl.Int32,
                                            'ret': pl.Float64, 'mkt': pl.Float64})
            cutoff = 120 if max(bars['minute']) > 200 else 24
            bars = DATAVENDOR.MKLINE.reform_mkline(bars.sort(['secid', 'minute']), with_ret=True)
            bars = bars.with_columns((pl.col('minute') >= cutoff).cast(pl.Int32).alias('time_flag'))
            market = _half_day_market(bars)
            ret = pl.col('ret').cast(pl.Float64)
            return (bars.group_by(['time_flag', 'secid'], maintain_order=True)
                    .agg(pl.when(ret.is_finite().any()).then(
                        (1 + ret.filter(ret.is_finite())).product() - 1).alias('ret'))
                    .with_columns(pl.lit(day).alias('date')).join(market, on='time_flag'))

        halves = pl.concat([ampm(day) for day in dates], how='vertical_relaxed')
        return _apm_residual(_apm_signal(halves), momentum)


class inday_conf_persist(HfMomentumFactor):
    init_date = 20110101
    description = '20日过度自信因子,极端下跌与极端上涨分钟时刻中位数之差,均值排名减波动排名'

    def calc_factor(self, date: int):
        dates = DATAVENDOR.CALENDAR.trailing(date , 20 , 'td')

        def conf_persist(date : int):
            df = DATAVENDOR.MKLINE.get_kline(date , with_ret = True)
            ret = df.group_by('secid').agg(((pl.col('ret') + 1).product() - 1).alias('ret'))
            df = df.with_columns(
                pl.col('ret').mean().over('secid').alias('ret_mean') , pl.col('ret').std().over('secid').alias('ret_std') ,
            ).with_columns(
                (pl.col('ret_mean') + pl.col('ret_std')).alias('upper') , (pl.col('ret_mean') - pl.col('ret_std')).alias('lower')
            ).with_columns(
                (pl.col('ret') > pl.col('upper')).alias('up') , (pl.col('ret') < pl.col('lower')).alias('down')
            )
            cp_down = df.filter(pl.col('down') == 1).group_by('secid').agg(pl.col('minute').median().alias('cp_down'))
            cp_up = df.filter(pl.col('up') == 1).group_by('secid').agg(pl.col('minute').median().alias('cp_up'))
            df = cp_down.join(cp_up , on = 'secid' , how = 'inner').with_columns(
                (pl.col('cp_down') - pl.col('cp_up')).alias('conf_persist')
            ).with_columns(
                pl.lit(date).alias('date')
            ).join(ret , on = 'secid' , how = 'inner')
            return df.select('secid' , 'date' , 'ret' , 'conf_persist')

        cp = pl.concat([conf_persist(date) for date in dates])
        cp = cp.group_by('secid').agg(
            pl.col('conf_persist').mean().alias('cp_mean') ,pl.col('conf_persist').std().alias('cp_std') ,
        ).with_columns(
            (pl.col('cp_mean').rank() - pl.col('cp_std').rank()).alias('conf_persist')
        )
        cp = cp.to_pandas().set_index('secid')['conf_persist']
        return cp
    
class inday_regain_conf_persist(HfMomentumFactor):
    init_date = 20110101
    description = '20日重拾自信因子,过度自信指标剔除日收益后的残差,均值排名减波动排名'

    def calc_factor(self, date: int):
        dates = DATAVENDOR.CALENDAR.trailing(date , 20 , 'td')

        def conf_persist(date : int):
            df = DATAVENDOR.MKLINE.get_kline(date , with_ret = True)
            ret = df.group_by('secid').agg(((pl.col('ret') + 1).product() - 1).alias('ret'))
            df = df.with_columns(
                pl.col('ret').mean().over('secid').alias('ret_mean') , pl.col('ret').std().over('secid').alias('ret_std') ,
            ).with_columns(
                (pl.col('ret_mean') + pl.col('ret_std')).alias('upper') , (pl.col('ret_mean') - pl.col('ret_std')).alias('lower')
            ).with_columns(
                (pl.col('ret') > pl.col('upper')).alias('up') , (pl.col('ret') < pl.col('lower')).alias('down')
            )
            cp_down = df.filter(pl.col('down') == 1).group_by('secid').agg(pl.col('minute').median().alias('cp_down'))
            cp_up = df.filter(pl.col('up') == 1).group_by('secid').agg(pl.col('minute').median().alias('cp_up'))
            df = cp_down.join(cp_up , on = 'secid' , how = 'inner').with_columns(
                (pl.col('cp_down') - pl.col('cp_up')).alias('conf_persist')
            ).with_columns(
                pl.lit(date).alias('date')
            ).join(ret , on = 'secid' , how = 'inner')
            return df.select('secid' , 'date' , 'ret' , 'conf_persist')
        
        rcp = pl.concat([conf_persist(date) for date in dates]).sort(['secid', 'date'])
        rcp = neutral_resid_pl(rcp , 'ret' , 'conf_persist' , 'date')
        rcp = rcp.group_by('secid', maintain_order=True).agg(
            pl.col('resid').mean().alias('rcp_mean') ,
            pl.col('resid').std().alias('rcp_std') ,
        ).with_columns(
            (pl.col('rcp_mean').rank() - pl.col('rcp_std').rank()).alias('regain_conf_persist')
        )
        rcp = rcp.to_pandas().set_index('secid')['regain_conf_persist']
        return rcp
    
class inday_high_time(HfMomentumFactor):
    init_date = 20110101
    description = '20日日内最高价出现时刻,取价格前5高分钟的中位时刻后求均值'

    def calc_factor(self, date: int):
        dates = DATAVENDOR.CALENDAR.trailing(date , 20 , 'td')
        def high_time(date : int):
            df = DATAVENDOR.MKLINE.get_kline(date , with_ret = True)
            df = df.with_columns(
                pl.col('high').top_k(5).min().over('secid').alias('high_flag') ,
            ).with_columns(
                (pl.col('high') >= pl.col('high_flag')).alias('high_flag')
            ).filter(pl.col('high_flag') == 1).group_by('secid').agg(
                pl.col('minute').median().alias('high_flag')
            )
            return df.select('secid' , 'high_flag')
        
        df = pl.concat([high_time(date) for date in dates])
        df = df.group_by('secid').agg(pl.col('high_flag').mean().alias('high_flag'))
        df = df.to_pandas().set_index('secid')['high_flag']
        return df
    
class inday_incvol_mom(HfMomentumFactor):
    init_date = 20110101
    description = '20日成交量递增分钟的分钟收益率累计和'

    def calc_factor(self, date: int):
        dates = DATAVENDOR.CALENDAR.trailing(date , 20 , 'td')
        def incvol_ret(date : int):
            df = DATAVENDOR.MKLINE.get_kline(date , with_ret = True)
            df = df.with_columns(
                (pl.col('volume') > pl.col('volume').shift(1)).over('secid').alias('incvol_flag') 
            ).filter(pl.col('incvol_flag') == 1).group_by('secid').agg(
                pl.col('ret').sum().alias('incvol_ret')
            )
            return df.select('secid' , 'incvol_ret')
        df = pl.concat([incvol_ret(date) for date in dates])
        df = df.group_by('secid').agg(
            pl.col('incvol_ret').sum().alias('incvol_ret')
        ).to_pandas().set_index('secid')['incvol_ret']
        return df
    
class inday_trend_avg(HfMomentumFactor):
    init_date = 20110101
    description = '20日VWAP对交易时刻回归斜率均值,剔除20日累计收益'

    def calc_factor(self, date: int):
        dates = DATAVENDOR.CALENDAR.trailing(date , 20 , 'td')
        mom20 = DATAVENDOR.TRADE.get_returns(min(dates) , date , return_type = 'close' , pivot = False , mask = False)
        mom20 = (mom20 + 1).groupby('secid')['pctchange'].prod() - 1
        def price_trend(date : int):
            df = DATAVENDOR.MKLINE.get_kline(date)
            df = df.group_by('secid').agg(
                (positive_ratio(pl.corr('vwap', 'minute') * pl.col('vwap').std(), pl.col('minute').std())).alias('trend')
            )
            return df.select('secid' , 'trend')

        trend = pl.concat([price_trend(date) for date in dates]).group_by('secid').agg(
            pl.col('trend').mean().alias('trend_avg')
        ).to_pandas().set_index('secid')['trend_avg'].reindex(mom20.index)
        trend = lm_resid(mom20 , trend)
        return trend
    
class inday_trend_std(HfMomentumFactor):
    init_date = 20110101
    description = '20日VWAP对交易时刻回归斜率标准差,剔除20日收益波动'

    def calc_factor(self, date: int):
        dates = DATAVENDOR.CALENDAR.trailing(date , 20 , 'td')
        mom20 = DATAVENDOR.TRADE.get_returns(min(dates) , date , return_type = 'close' , pivot = False , mask = False)
        mom20 = mom20.groupby('secid')['pctchange'].std()
        assert isinstance(mom20 , pd.Series) , f'mom20 must be a pandas series, but got {type(mom20)}'

        def price_trend(date : int):
            df = DATAVENDOR.MKLINE.get_kline(date)
            df = df.group_by('secid').agg(
                (positive_ratio(pl.corr('vwap', 'minute') * pl.col('vwap').std(), pl.col('minute').std())).alias('trend')
            )
            return df.select('secid' , 'trend')
        
        trend = pl.concat([price_trend(date) for date in dates]).group_by('secid').agg(
            pl.col('trend').std().alias('trend_std')
        ).to_pandas().set_index('secid')['trend_std'].reindex(mom20.index)
        trend = lm_resid(mom20 , trend)
        return trend
    
class inday_vwap_diff_hlvol(HfMomentumFactor):
    init_date = 20110101
    description = '20日按成交量中位数划分高低组,高低成交量分钟VWAP相对差值'

    def calc_factor(self, date: int):
        dates = DATAVENDOR.CALENDAR.trailing(date , 20 , 'td')
        def high_vol(date : int):
            df = DATAVENDOR.MKLINE.get_kline(date , with_ret = True)
            df = df.with_columns(
                pl.col('volume').median().over('secid').alias('vol_flag')
            ).with_columns(
                (pl.col('volume') >= pl.col('vol_flag')).alias('vol_flag')
            )
            return df.select('secid' , 'vol_flag' , 'vwap')
        df = pl.concat([high_vol(date) for date in dates])
        vwap_h = df.filter(pl.col('vol_flag') == 1).group_by('secid').agg(
            pl.col('vwap').mean().alias('vwap_h')
        )
        vwap_l = df.filter(pl.col('vol_flag') == 0).group_by('secid').agg(
            pl.col('vwap').mean().alias('vwap_l')
        )
        df = vwap_h.join(vwap_l , on = 'secid' , how = 'inner').with_columns(
            (pl.col('vwap_h') - pl.col('vwap_l')).alias('vwap_diff') ,
            ((pl.col('vwap_h') + pl.col('vwap_l')) / 2).alias('vwap_avg') ,
        ).with_columns(
            (positive_ratio(pl.col('vwap_diff'), pl.col('vwap_avg'))).alias('vwap_diff_pct')
        )
        return df.to_pandas().set_index('secid')['vwap_diff_pct']
    
class mom_high_volcv(HfMomentumFactor):
    init_date = 20110101
    description = '20日成交量变异系数排名前5交易日的日收益率均值'

    def calc_factor(self, date: int):
        dates = DATAVENDOR.CALENDAR.trailing(date , 20 , 'td')
        def vol_z(date : int):
            df = DATAVENDOR.MKLINE.get_kline(date)
            df = df.group_by('secid').agg(
                (positive_ratio(pl.col('volume').std(), pl.col('volume').mean())).alias('vol_z') ,
                pl.lit(date).alias('date')
            )
            return df.select('secid' , 'date' , 'vol_z')
        df = pl.concat([vol_z(date) for date in dates])
        df = df.with_columns(
            pl.col('vol_z').rank().over('secid').alias('top_z')
        ).with_columns(
            (pl.col('top_z') > 15.0).alias('top_z_flag')
        )
        df = df.filter(pl.col('top_z_flag') == 1).to_pandas().set_index('secid')
        day_rets = DATAVENDOR.TRADE.get_returns(min(dates) , date , return_type = 'close' , pivot = False , mask = False)
        df = df.merge(day_rets , on = ['secid' , 'date'] , how = 'inner')
        return df.groupby('secid')['pctchange'].mean()
    
class mom_high_pstd(HfMomentumFactor):
    init_date = 20110101
    description = '20日分钟收益率波动率排名前5交易日的日收益率均值'

    def calc_factor(self, date: int):
        dates = DATAVENDOR.CALENDAR.trailing(date , 20 , 'td')
        def vol_z(date : int):
            df = DATAVENDOR.MKLINE.get_kline(date , with_ret = True)
            df = df.group_by('secid').agg(
                (pl.col('ret').std()).alias('ret_std') ,
                pl.lit(date).alias('date')
            )
            return df.select('secid' , 'date' , 'ret_std')
        df = pl.concat([vol_z(date) for date in dates])
        df = df.with_columns(
            pl.col('ret_std').rank().over('secid').alias('top_std')
        ).with_columns(
            (pl.col('top_std') > 15.0).alias('top_std_flag')
        )
        df = df.filter(pl.col('top_std_flag') == 1).to_pandas().set_index('secid')
        day_rets = DATAVENDOR.TRADE.get_returns(min(dates) , date , return_type = 'close' , pivot = False , mask = False)
        df = df.merge(day_rets , on = ['secid' , 'date'] , how = 'inner')
        return df.groupby('secid')['pctchange'].mean()
