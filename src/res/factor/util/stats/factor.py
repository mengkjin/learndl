"""
Statistical functions for StockFactor
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from typing import Any , Literal , TypeAlias

from src.proj import CALENDAR , Base
from src.data import DATAVENDOR 

from src.res.factor.util.classes import StockFactor
from .basic import eval_stats , eval_ic_stats , eval_qtile_by_day

__all__ = [
    'calc_frontface' , 'calc_coverage' , 'calc_ic_curve' , 'calc_ic_decay' , 
    'calc_ic_indus' , 'calc_ic_year' , 'calc_ic_benchmark' , 'calc_ic_monotony' ,
    'calc_pnl_curve' , 'calc_style_corr' , 'calc_group_return' , 'calc_group_percentile' ,
    'calc_group_curve' , 'calc_group_decay' , 'calc_group_year' , 'calc_distrib_curve' , 'calc_distrib_qtile'
]

DirectionType : TypeAlias = Literal[1,0,-1]

def calc_frontface(
    factor : StockFactor , benchmark : Base.alias.SingleBenchmark = None , 
    nday : int = 10 , lag : int = 2 , ic_type  : Base.lit.ICType = 'spearman' ,
    ret_type : Base.lit.ReturnType = 'close'
) -> pd.DataFrame:
    factor = factor.within(benchmark)
    ic_table = factor.eval_ic(nday , lag , ic_type , ret_type)
    ic_stats = eval_ic_stats(ic_table , nday = nday)
    df = ic_stats.drop(columns=['sum']).rename(
        columns={
            'avg': 'IC_avg', 'std': 'IC_std','year_ret':'IC(ann)','ir': 'ICIR',
            'abs_avg' :'|IC|_avg' , 'cum_mdd': 'IC_mdd'
        }, errors='raise')
    return df

def calc_coverage(factor : StockFactor , benchmark : Base.alias.SingleBenchmark = None) -> pd.DataFrame:
    return factor.coverage(benchmark).reset_index().melt(id_vars=['date'],var_name='factor_name',value_name='coverage')

def calc_ic_curve(
    factor : StockFactor , benchmark : Base.alias.SingleBenchmark = None , 
    nday : int = 10 , lag : int = 2 ,  ma_windows : Base.intNums = [10,20] ,
    ic_type  : Base.lit.ICType = 'spearman' ,
    ret_type : Base.lit.ReturnType = 'close'
) -> pd.DataFrame:
    factor = factor.within(benchmark)
    ic_table = factor.eval_ic(nday , lag , ic_type , ret_type).reset_index().\
        melt(id_vars=['date'],var_name='factor_name',value_name='ic').set_index(['date','factor_name'])
    ic_curve = ic_table.join(ic_table.groupby('factor_name',observed=False).cumsum().rename(columns={'ic':'cum_ic'}))

    ma_windows = Base.ensure_int_list(ma_windows , [])
    grouped = ic_table.reset_index('factor_name').groupby('factor_name',observed=False)
    for ma in ma_windows:
        rolling_mean : pd.DataFrame | Any = grouped.rolling(ma).mean()
        ic_curve = ic_curve.join(rolling_mean.rename(columns={'ic':f'ma_{ma}'}))
    ic_curve = ic_curve.reset_index()
    return ic_curve

def calc_ic_decay(
    factor : StockFactor , benchmark : Base.alias.SingleBenchmark = None , 
    nday : int = 10 , lag_init : int = 2 , lag_num : int = 5 ,
    ic_type : Base.lit.ICType = 'spearman' , 
    ret_type : Base.lit.ReturnType = 'close'
) -> pd.DataFrame:
    """
    nday : days of future return
    lag_init : starting lag of most recent future return , usually 1 or 2
    lag_num  : how many lagging period to calculate ic
    benchmark : within some benchmark
    """
    factor = factor.within(benchmark)
    decay_pnl_dfs : list[pd.DataFrame] = []
    for lag in range(lag_num):
        decay_pnl = factor.eval_ic(nday , lag_init + lag * nday , ic_type , ret_type)
        decay_pnl_dfs.append(pd.DataFrame({'lag_type':f'lag{lag}','ic_mean':decay_pnl.mean()}))
    decay_pnl_df = pd.concat(decay_pnl_dfs, axis=0).reset_index()
    return decay_pnl_df

def calc_ic_indus(  
    factor : StockFactor , benchmark : Base.alias.SingleBenchmark = None , 
    nday : int = 10 , lag : int = 2 , ic_type  : Base.lit.ICType = 'spearman' ,
    ret_type : Base.lit.ReturnType = 'close'
) -> pd.DataFrame:
    factor = factor.within(benchmark) 
    ic_indus = factor.eval_ic_indus(nday , lag , ic_type , ret_type)
    ic_mean = ic_indus.groupby(['industry','factor_name'])['ic_indus'].mean()
    ic_std  = ic_indus.groupby(['industry','factor_name'])['ic_indus'].std()
    ic_ir   = ic_mean / (ic_std + 1e-6)
    assert isinstance(ic_mean , pd.Series) and isinstance(ic_ir , pd.Series) , (ic_mean , ic_ir)
    ic_stats = pd.concat([ic_mean.rename('avg') , ic_ir.rename('ir')] , axis=1, sort=True).reset_index()
    return ic_stats

def calc_ic_year(
    factor : StockFactor , benchmark : Base.alias.SingleBenchmark = None , 
    nday : int = 10 , lag : int = 2 , ic_type  : Base.lit.ICType = 'spearman' ,
    ret_type : Base.lit.ReturnType = 'close'
) -> pd.DataFrame:
    factor = factor.within(benchmark)
    ic_table = factor.eval_ic(nday , lag , ic_type , ret_type)
    
    full_rslt = eval_ic_stats(ic_table , nday = nday).assign(year = 'all')
    grouped = ic_table.assign(year = ic_table.index.astype(str).str[:4]).groupby(['year'])
    year_rslt = grouped.apply(eval_ic_stats , nday = nday , include_groups = False).reset_index(drop=False)

    rtn = pd.concat((year_rslt, full_rslt), axis=0)
    return rtn

def calc_ic_benchmark(
    factor : StockFactor , benchmark : Base.alias.SingleBenchmark = None , 
    nday : int = 10 , lag : int = 2 , ic_type  : Base.lit.ICType = 'spearman' ,
    ret_type : Base.lit.ReturnType = 'close'
) -> pd.DataFrame:
    factor = factor.within(benchmark)
    ic_table = factor.eval_ic(nday , lag , ic_type , ret_type)
    ic_stats = eval_ic_stats(ic_table , nday = nday)
    return ic_stats

def calc_ic_monotony(
    factor : StockFactor , benchmark : Base.alias.SingleBenchmark = None , 
    nday : int = 10 , lag_init : int = 2 , ret_type : Base.lit.ReturnType = 'close'
) -> pd.DataFrame:
    factor = factor.within(benchmark)
    grp_perf = factor.eval_group_perf(nday , lag_init , 100 , True , ret_type)
    if grp_perf.empty:
        return grp_perf
    grp_perf = grp_perf.drop(columns=['start' , 'end'])
    grouped = grp_perf.groupby(['factor_name', 'group'],observed=False)['group_ret']

    ret_mean : pd.Series | Any = grouped.mean()
    ret_mean = ret_mean.rename('grp_ret') * 243 / nday

    ret_std : pd.Series | Any = grouped.std()
    ret_std = ret_std.rename('grp_std') * np.sqrt(243 / nday)

    ret_ir : pd.Series | Any = ret_mean / (ret_std + 1e-6)
    ret_ir = ret_ir.rename('grp_ir')

    rtn = pd.concat([ret_mean, ret_std, ret_ir], axis=1, sort=True)
    rtn = pd.DataFrame(rtn.rename_axis('stats_name', axis='columns').stack() , columns=pd.Index(['stats_value'])).reset_index()
    return rtn

def calc_pnl_curve(
    factor : StockFactor , benchmark : Base.alias.SingleBenchmark = None , 
    nday : int = 10 , lag : int = 2 , group_num : int = 10 ,
    ret_type : Base.lit.ReturnType = 'close' , direction : DirectionType = 0 ,
) -> pd.DataFrame:
    factor = factor.within(benchmark)
    pnl = factor.eval_weighted_pnl(nday , lag , group_num , ret_type , direction)
    pnl = pnl.join(pnl.groupby(['factor_name' , 'weight_type']).cumsum().rename(columns={'ret':'cum_ret'})).reset_index()
    pnl = pd.concat([pnl.groupby(['factor_name' , 'weight_type'])['date'].min().reset_index().assign(cum_ret = 0.) , pnl])
    pnl['date'] = CALENDAR.offset(pnl['date'] , lag + nday - 1 , 'td')
    return pnl

def calc_style_corr(
    factor : StockFactor , benchmark : Base.alias.SingleBenchmark = None
) -> pd.DataFrame:
    factor = factor.within(benchmark)
    cache = factor.cache_factor_stats['style_corr']
    params = {'bm': str(factor.benchmark)}
    # The input frame can contain only the new cross-sections; date may also
    # include historical report dates supplied by set_pseudo_date.
    actual = cache.dates_not_in_stat(params, factor.data_date)
    if len(actual):
        from src.res.factor.util.classes.analysis_inputs import evaluation_input
        style = evaluation_input('style', factor.secid, actual)
        if style is None:
            style = DATAVENDOR.risk_style_exp(factor.secid, actual).to_dataframe()

        def df_style_corr(subdf: pd.DataFrame):
            return subdf.corr(method='spearman').loc[factor.factor_names, style.columns.values]

        grouped = factor.frame().merge(style, on=['secid', 'date'], how='inner').groupby('date', observed=True)
        df = grouped[[*factor.factor_names, *style.columns]].apply(df_style_corr)
        if not df.empty:
            df.index = df.index.set_names(['date', 'factor_name'])
            cache.append_stat(params, df.reset_index())
    stat = cache.get_stat(params)
    if stat.empty:
        return stat
    return stat.loc[stat.date.isin(factor.date) & stat.factor_name.isin(factor.factor_names)].reset_index(drop=True)

def calc_group_return(
    factor : StockFactor , benchmark : Base.alias.SingleBenchmark = None , 
    nday : int = 10 , lag : int = 2 , group_num : int = 10 , 
    ret_type : Base.lit.ReturnType = 'close'
) -> pd.DataFrame:
    factor = factor.within(benchmark)
    grp_perf = factor.eval_group_perf(nday , lag , group_num , True , ret_type)
    if grp_perf.empty:
        return grp_perf
    grp_perf = grp_perf.drop(columns=['start' , 'end']).set_index(['factor_name','group'])
    grp = grp_perf.groupby(['factor_name' , 'group'] , observed=False)['group_ret'].mean().reset_index()
    grp = grp.pivot_table('group_ret','factor_name','group',observed=False).reset_index(drop=False)
    return grp

def calc_group_percentile(
    factor : StockFactor , benchmark : Base.alias.SingleBenchmark = None , 
    nday : int = 10 , lag : int = 2 , group_num : int = 10 , 
    ret_type : Base.lit.ReturnType = 'close'
) -> pd.DataFrame:
    """Mean realized future-return percentile by predicted group.

    Uses the same grouping as ``calc_group_return``, but averages the
    cross-sectional rank of future return rather than excess return magnitude.
    Random ranking sits at 0.5; a monotonic curve means the model ranks well
    even when mean-return bars are distorted by heavy tails.
    """
    factor = factor.within(benchmark)
    grp_perf = factor.eval_group_perf(nday , lag , group_num , False , ret_type , as_rank = True)
    if grp_perf.empty:
        return grp_perf
    grp_perf = grp_perf.drop(columns=['start' , 'end']).set_index(['factor_name','group'])
    grp = grp_perf.groupby(['factor_name' , 'group'] , observed=False)['group_ret'].mean().reset_index()
    grp = grp.pivot_table('group_ret','factor_name','group',observed=False).reset_index(drop=False)
    return grp

def calc_group_curve(
    factor : StockFactor , benchmark : Base.alias.SingleBenchmark = None , 
    nday : int = 10 , lag : int = 2 , group_num : int = 10 , excess = False , 
    ret_type : Base.lit.ReturnType = 'close'
) -> pd.DataFrame:
    factor = factor.within(benchmark)
    grp_perf = factor.eval_group_perf(nday , lag , group_num , excess , ret_type).set_index(['factor_name','group'])
    min_date : pd.Series | Any = grp_perf.groupby(grp_perf.index.names , observed=False)['date'].min()
    grp_perf0 = (min_date - 1).to_frame().assign(group_ret = 0.)
    df = pd.concat([grp_perf0 , grp_perf]).set_index('date' , append=True).sort_values(['group' , 'date'])
    group_ret : pd.Series | Any = df.groupby(['factor_name','group'] , observed=True)['group_ret'].cumsum()
    group_ret_df : pd.DataFrame | Any = group_ret.rename('cum_ret').reset_index()
    return group_ret_df

def calc_group_decay(
    factor : StockFactor , benchmark : Base.alias.SingleBenchmark = None , 
    nday : int = 10 , lag_init : int = 2 , group_num : int = 10 ,
    lag_num : int = 5 , ret_type : Base.lit.ReturnType = 'close'
) -> pd.DataFrame:
    factor = factor.within(benchmark)

    decay_grp_perfs : list[pd.DataFrame] = []
    for lag in range(lag_num):
        grp_perf = factor.eval_group_perf(nday , lag_init + lag * nday , group_num , True , ret_type).drop(columns=['start' , 'end'])
        decay_grp_perfs.append(pd.DataFrame({'lag_type':f'lag{lag}',**grp_perf}))
    decay_grp_perf = pd.concat(decay_grp_perfs, axis=0).reset_index()

    grouped = decay_grp_perf.groupby(['factor_name', 'group', 'lag_type'],observed=False)['group_ret']

    ret_mean : pd.Series | Any = grouped.mean()
    ret_mean = ret_mean.rename('decay_grp_ret') * 243 / nday

    ret_std : pd.Series | Any = grouped.std()
    ret_std = ret_std.rename('decay_grp_std') * np.sqrt(243 / nday)

    ret_ir : pd.Series | Any = ret_mean / (ret_std + 1e-6)
    ret_ir = ret_ir.rename('decay_grp_ir')

    rtn = pd.concat([ret_mean, ret_std, ret_ir], axis=1, sort=True)
    rtn = pd.DataFrame(rtn.rename_axis('stats_name', axis='columns').stack() , columns=pd.Index(['stats_value']))
    return rtn.reset_index()

def calc_group_year(
    factor : StockFactor , benchmark : Base.alias.SingleBenchmark = None ,
    nday : int = 10 , lag : int = 2 , group_num : int = 10 ,
    ret_type : Base.lit.ReturnType = 'close'
) -> pd.DataFrame:
    factor = factor.within(benchmark)
    grp_perf = factor.eval_group_perf(nday , lag , group_num , True , ret_type).drop(columns=['start' , 'end'])
    if grp_perf.empty:
        return pd.DataFrame()
    # Compare daily extreme sides, not a global numeric group label: ties make
    # the number of groups vary by date. Preserve the existing ex-post side choice.
    ordered = grp_perf.dropna(subset=['group_ret']).sort_values('group')
    keys = ['date', 'factor_name']
    extremes = pd.concat([ordered.groupby(keys).head(1).assign(side='bottom'),
                          ordered.groupby(keys).tail(1).assign(side='top')])
    best = extremes.groupby(['factor_name','side'])['group_ret'].sum().reset_index().sort_values('group_ret').drop_duplicates('factor_name',keep='last')
    top_perf = extremes.merge(best[['factor_name','side']],on=['factor_name','side'])
    if top_perf.empty:
        return pd.DataFrame()
    top_perf = top_perf.set_index(['date', 'factor_name'])['group_ret'].unstack()

    scd, ecd = str(top_perf.index[0]), str(top_perf.index[-1])
    factor_list = top_perf.columns.to_list()

    top_perf['year'] = top_perf.index.astype(str).str[:4]
    year_rslt = top_perf.groupby(['year'])[factor_list].apply(eval_stats , include_groups = False).reset_index(drop=False)

    year_rslt['range'] = year_rslt['year'] + '0101-' + year_rslt['year'] + '1231'
    year_rslt.loc[year_rslt['year'] == scd[:4], 'range'] = f'{scd}-' + year_rslt['year'] + '1231'
    year_rslt.loc[year_rslt['year'] == ecd[:4], 'range'] = year_rslt['year'] + f'0101-{ecd}'

    full_rslt = eval_stats(top_perf[factor_list]).reset_index(drop=False)
    full_rslt['year'] = 'all'
    full_rslt['range'] = f'{scd}-{ecd}'

    rtn = pd.concat((year_rslt, full_rslt), axis=0)
    rtn['year_ret'] = rtn['avg'] * 243 / nday
    rtn['std'] = rtn['std'] * np.sqrt(243 / nday)
    rtn['ir'] = rtn['ir'] * np.sqrt(243 / nday)
    best['group'] = best.side.map({'bottom':1, 'top':group_num})
    rtn = pd.merge(rtn, best[['factor_name', 'group', 'side']], on=['factor_name'], how='left')
    rtn = rtn.set_index(['factor_name', 'year', 'group' , 'range']).sort_index().reset_index()
    return rtn

def calc_distrib_curve(
    factor : StockFactor , benchmark : Base.alias.SingleBenchmark = None , 
    sampling_date_num : int = 20 , hist_bins : int = 50 ,
) -> pd.DataFrame:
    factor = factor.within(benchmark)
    use_date = factor.date[::(len(factor.date) / sampling_date_num).__ceil__()]
    rtn_dfs : list[pd.DataFrame] = []
    for factor_name in factor.factor_names:
        hist_dict = {}
        for date in use_date:
            factor_sample = factor.select(date = date , factor_name = factor_name).frame().iloc[:,0]
            cnts, bins = np.histogram(factor_sample, bins=hist_bins, density=False)
            hist_dict[date] = (cnts, bins)
        hist_df = pd.DataFrame(hist_dict, index=pd.Index(['hist_cnts', 'hist_bins'])).T
        hist_df['factor_name'] = factor_name
        rtn_dfs.append(hist_df)
    rtn = pd.concat(rtn_dfs, axis=0)
    rtn.index.rename('date', inplace=True)
    rtn = rtn.reset_index(drop=False).loc[:,['date' , 'factor_name', 'hist_cnts', 'hist_bins']]
    return rtn

def calc_distrib_qtile(factor : StockFactor , benchmark : Base.alias.SingleBenchmark = None , scaling : bool = True) -> pd.DataFrame:
    factor = factor.within(benchmark)
    qtile = factor.frame().groupby(['date']).apply(eval_qtile_by_day , scaling = scaling , include_groups = False).reset_index()
    return qtile