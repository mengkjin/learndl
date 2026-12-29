"""
StockFactor class is used to store and manipulate factor data
factor data can be a pandas DataFrame , a pandas Series , a DataBlock , a StockFactor , or a dictionary of pd.Series
can include multiple factors

example:
    factor = StockFactor(factor_data)
    factor.normalize()
    factor.analyze()
    factor.eval_ic()
    factor.eval_group_perf()
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import warnings

from copy import deepcopy
from functools import cached_property
from pathlib import Path
from typing import Any , Literal  , TypeAlias

from src.proj import DB , CALENDAR , Logger , Base , Save , Load
from src.shared.numeric.transform import standard_normal , winsorize
from src.shared.numeric.factor_groups import GROUPING_VERSION, factor_groups
from src.data import DataBlock , DATAVENDOR

from src.res.core.alpha import AlphaModel
from src.res.risk.risk_model import RISK_MODEL
from src.res.portfolio import Benchmark
from src.res.universe import Universe

__all__ = [
    'StockFactor', 'CacheFactorStats', 'FactorStats', 'dfAny', 'seriesAny', 'DirectionType',
    'append_indus', 'append_ffmv', 'append_fut_ret', 'melt_frame', 'pivot_frame', 'whiten', 'winsor',
    'fillna', 'neutralize', 'series_grouping', 'eval_grp_avg', 'normalize_df', 'pnl_weights',
    'eval_weighted_pnl', 'param_match', 'common_elements',
]

dfAny : TypeAlias = pd.DataFrame | Any
seriesAny : TypeAlias = pd.Series | Any
DirectionType : TypeAlias = Literal[1,0,-1]

def append_indus(df : pd.DataFrame) -> pd.DataFrame:
    """
    append industry to factor dataframe
    """
    if df.empty:
        return df.assign(industry = [])
    old_index = df.index.names
    df = df.reset_index()
    secid = df['secid'].unique()
    date = df['date'].unique()
    from src.res.factor.core.classes.analysis_inputs import risk_industry_labels
    exposures = DATAVENDOR.risk_industry_exp(secid, date).to_dataframe()
    appending = risk_industry_labels(exposures).to_frame('industry')
    df = df.merge(appending , on = ['secid','date']).set_index(old_index)
    return df

def append_ffmv(df : pd.DataFrame) -> pd.DataFrame:
    """
    append fmv to factor dataframe
    """
    if df.empty:
        return df.assign(ffmv = [])
    secid = df.index.get_level_values('secid').unique().to_numpy()
    date = df.index.get_level_values('date').unique().to_numpy()
    old_index = df.index.names
    appending = DATAVENDOR.ffmv(secid , date).to_dataframe()
    df = df.reset_index().merge(appending , on = ['secid','date']).set_index(old_index)
    return df

def append_fut_ret(df : pd.DataFrame , nday : int = 10 , lag : int = 2 , ret_type : Base.lit.ReturnType = 'close') -> pd.DataFrame:
    """
    append future return to factor dataframe
    example:
        df = append_fut_ret(df , nday = 10 , lag = 2 , ret_type = 'close')
    """
    if df.empty:
        return df.assign(ret = [])
    secid = df.index.get_level_values('secid').unique().to_numpy()
    date = df.index.get_level_values('date').unique().to_numpy()
    old_index = df.index.names
    from src.res.factor.core.classes.analysis_inputs import return_labels
    appending = return_labels(secid, date, (nday, lag, ret_type))
    df = df.reset_index().merge(appending , on = ['secid','date']).set_index(old_index)
    return df

def melt_frame(df : pd.DataFrame) -> pd.DataFrame:
    """
    melt the dataframe from wide to long
    """
    if 'factor_name' in df.index.names:
        return df
    elif len(df.columns) == 1:
        col_name = df.columns[0]
        melted = df.rename(columns={col_name: 'value'})
        melted['factor_name'] = col_name
        return melted.set_index('factor_name' , append=True)
    else:
        return df.melt(var_name = 'factor_name' , ignore_index = False).set_index('factor_name' , append=True)

def _pivot_named_stat(df : pd.DataFrame , value : str , column : str , prefix : str) -> pd.DataFrame:
    """Pivot a long stats frame. An empty frame has no groups to spread."""
    if df.empty or value not in df.columns or column not in df.columns:
        return pd.DataFrame()
    return df.pivot_table(index = ['date'] , values = value , columns = column , observed = True).\
        rename(columns = lambda x: f'{prefix}{x}')

def pivot_frame(df : pd.DataFrame) -> pd.DataFrame:
    """
    pivot the dataframe from long to wide
    """
    if 'factor_name' in df.index.names:
        if df.index.get_level_values('factor_name').nunique() == 1:
            return df.rename(columns={'value': df.index.get_level_values('factor_name')[0]}).reset_index(['factor_name'] , drop=True)
        else:
            return df.pivot_table(index = ['date' , 'secid'] , columns = 'factor_name' , values = 'value')
    else:
        return df

def whiten(df : dfAny, ffmv_weighted = False , pivot = True) -> pd.DataFrame:
    """
    whiten the factors by date / factor_name , weight can be ffmv or not
    """
    df = melt_frame(df)
    if df.empty:
        # An all-missing cross-section has no dispersion to standardize.
        return pivot_frame(df) if pivot else df
    if ffmv_weighted:
        df = append_ffmv(df)
        # df = df.groupby(by=['date' , 'factor_name'] , group_keys=False).apply(lambda x:whiten(x['value'] , weight = x['weight']))
        df = df.groupby(by=['date' , 'factor_name']).transform(lambda x:standard_normal(x['value'] , weight = x['weight']))
    else:
        df = df.groupby(by=['date' , 'factor_name']).transform(standard_normal)
    # if isinstance(df , pd.Series): df = df.to_frame()
    if pivot: 
        df = pivot_frame(df)
    return df

def winsor(df : dfAny , pivot = True , **kwargs) -> pd.DataFrame:
    """
    winsorize the factors by date / factor_name
    """
    df = melt_frame(df)
    if df.empty:
        # No finite observations left, so there is no cross-section to clip.
        # pandas groupby.transform concatenates group results and raises on an empty list.
        return pivot_frame(df) if pivot else df
    df = df.groupby(by=['date' , 'factor_name']).transform(winsorize , **kwargs)
    if isinstance(df , pd.Series): 
        df = df.to_frame()
    if pivot: 
        df = pivot_frame(df)
    return df

def fillna(
    df : dfAny , fill_method : Base.lit.FactorFillNanMethod = 'zero' ,
    pivot = True , **kwargs
) -> pd.DataFrame:
    """
    fill NA values of factors by date / factor_name
    """
    df = melt_frame(df)
    if fill_method == 'drop':
        df = df.dropna()
    elif fill_method == 'zero':
        df = df.fillna(0)
    elif fill_method == 'ffill':
        df = df.groupby(by=['date' , 'factor_name']).ffill()
    elif fill_method == 'mean':
        df = df.groupby(by=['date' , 'factor_name']).transform(lambda x: x.fillna(x.mean()))
    elif fill_method == 'median':
        df = df.groupby(by=['date' , 'factor_name']).transform(lambda x: x.fillna(x.median()))
    else:
        df = append_indus(df)  
        if fill_method == 'indus_mean':
            df = df.groupby(by=['date' , 'factor_name' , 'industry']).transform(lambda x: x.fillna(x.mean()))
        elif fill_method == 'indus_median':
            df = df.groupby(by=['date' , 'factor_name' , 'industry']).transform(lambda x: x.fillna(x.median()))
        else:
            raise ValueError(f'fill_method {fill_method} not supported')
    df = df.fillna(0)
    if isinstance(df , pd.Series): 
        df = df.to_frame()
    if pivot: 
        df = pivot_frame(df)
    return df

def neutralize(df : dfAny , pivot = True , **kwargs) -> pd.DataFrame:
    """
    neutralize the factors by date / factor_name
    !! unrealized feature !!
    """
    if pivot: 
        df = pivot_frame(df)
    return df

def series_grouping(x : pd.Series , group_num : int , * , direction : int = 1 , strict_sparse_grouping = True) -> pd.Series:
    """
    group the series into group_num groups
    """
    bins = np.linspace(0,1,group_num + 1).tolist()
    labels = [i for i in range(1, group_num + 1)] if direction > 0 else [i for i in range(group_num, 0, -1)]

    data = x.rename('value').to_frame()
    if strict_sparse_grouping:
        data = x.rename('value').to_frame()
        data = data.sort_values('value')
        data['group'] = np.floor(np.arange(len(data)) / (len(data) + 1) * group_num) + 1
        data = data.reindex(x.index)
        return data['group'].astype(int)
    else:
        return pd.cut(x.rank(pct = True), bins=bins, labels=labels).rename('group')

def eval_grp_avg(
    x : pd.DataFrame , x_cols : list[str], y_name : str = 'ret', 
    group_num : int = 10 , excess = False , direction : int = 1 , strict_sparse_grouping = True ,
    as_rank : bool = False
) -> pd.DataFrame:
    """
    evaluate the group average of y (return, or its cross-sectional percentile)
    as_rank: average rank_pct(y) within each predicted group instead of raw/excess y.
        Rank is invariant to a cross-sectional constant, so this is the ordinal
        analogue of group excess return and is robust to heavy-tailed outliers.
    """
    y = pd.DataFrame(x[y_name], index=x.index, columns=pd.Index([y_name]))
    if as_rank:
        y[y_name] = y[y_name].rank(pct=True)
    
    rtn = list()
    for col in x_cols:
        valid = np.isfinite(x[col]) & np.isfinite(x[y_name])
        y = x.loc[valid, [y_name]].copy()
        if as_rank:
            y[y_name] = y[y_name].rank(pct=True)
        y['group'] = factor_groups(x.loc[valid, col], group_num, direction)
        if excess and not as_rank: 
            y[y_name] -= y[y_name].mean()
        grp_avg_ret = y.groupby('group' , observed = True)[y_name].mean().rename(col)
        if len(grp_avg_ret) < 2:
            grp_avg_ret[:] = np.nan
        rtn.append(grp_avg_ret)
    rtn = pd.concat(rtn, axis=1, sort=True)
    return rtn


def normalize_df(df : pd.DataFrame , fill_method : Base.lit.FactorFillNanMethod = 'drop' ,
                 weighted_whiten = False , order = ['fillna' , 'winsor' , 'whiten'] , inplace = False):
    """
    normalize the dataframe factor data by fill method , weighted whiten , and winsorize
    can specify the order of the steps
    """
    if df.empty:
        return df
    if 'date' not in df.index.names:
        df = df.set_index('date' , append=True)
    if 'secid' not in df.index.names:
        df = df.set_index('secid' , append=True)
    if None in df.index.names:
        df = df.reset_index([None] , drop=True)
    assert 'date' in df.index.names and 'secid' in df.index.names , f'df must have date and secid as index : {df}'
    factor_cols = list(df.columns)
    observed_dates = df.index.get_level_values('date')
    date_note = f'{int(observed_dates.min())}..{int(observed_dates.max())} ({observed_dates.nunique()} dates)'
    for step in order:
        if step == 'fillna':   
            df = fillna(df , fill_method = fill_method , pivot = False)
        elif step == 'winsor': 
            df = winsor(df , pivot = False)
        elif step == 'whiten': 
            df = whiten(df , ffmv_weighted = weighted_whiten , pivot = False)
        else:
            raise ValueError(f'step {step} not supported')
        if df.empty:
            # An all-missing cross-section cannot be winsorized; pandas groupby.transform
            # raises "No objects to concatenate". Report it and continue the update.
            Logger.error(
                f'All factor values are missing after {step} for {factor_cols} on {date_note}; '
                'normalization skipped so the update can continue'
            )
            return pd.DataFrame(columns=['date' , 'secid' , *factor_cols])
    df = pivot_frame(df).reset_index(['date' , 'secid']).reset_index(drop=True).rename_axis(None , axis = 1)
    return df

def pnl_weights(x : pd.DataFrame, weight_type : str, direction : Any = 1 , group_num : int = 10) -> seriesAny:
    """
    calculate the weights of the factors in calculation of weighted pnl
    """
    assert weight_type in ['long_short', 'top100' , 'long', 'short'] , weight_type
    assert np.all(np.sign(direction) != 0) , direction
    x = (x / np.nanstd(x, axis=0)) * np.sign(direction)
    def norm_weight(xx : seriesAny) -> seriesAny:
        return (xx / np.sum(xx, axis=0))
    eq_wgt = 1 / x.count(numeric_only=True)
    if weight_type == 'top100':
        wgt = norm_weight(x > x.quantile(1 - 100 / x.shape[0])) - eq_wgt
    elif weight_type == 'long':
        wgt = norm_weight(x > x.quantile(1 - 1 / group_num)) - eq_wgt
    elif weight_type == 'short':
        wgt = -1 * (norm_weight(x < x.quantile(1 / group_num)) - eq_wgt)
    elif weight_type == 'long_short':
        wgt = norm_weight(x > x.quantile(1 - 1 / group_num)) - norm_weight(x < x.quantile(1 / group_num))
    return wgt

def eval_weighted_pnl(x : pd.DataFrame , weight_type : str , direction : Any , group_num = 10 , y_name = 'ret') -> float:
    """
    evaluate the weighted pnl (top - bottom) of the factors
    """
    vals = x.drop(columns=[y_name])
    rets = x[[y_name]].to_numpy()
    weights = pnl_weights(vals, weight_type, direction, group_num)
    rtn = (weights * rets).sum(axis = 0)
    return rtn

def param_match(args1 : dict[str,Any] , args2 : dict[str,Any]) -> bool:
    """
    check if the parameters match each other perfectly
    """
    if len(args1) != len(args2): 
        return False
    matches = [k in args2 and args2[k] == v for k , v in args1.items()]
    return all(matches) 

def common_elements(lists : list[np.ndarray]) -> np.ndarray:
    """
    find the common elements of the lists
    """
    if len(lists) == 0:
        return np.array([] , dtype=int)
    elif len(lists) == 1:
        return lists[0]
    else:
        ds = lists[0]
        for list in lists[1:]:
            ds = np.intersect1d(ds , list)
        return ds

class FactorStats:
    """
    FactorStats class is used to store and manipulate factor statistics
    """
    available_stats : list[str] = ['ic' , 'ic_indus' , 'group_perf' , 'weighted_pnl' , 'coverage', 'style_corr']
    unique_keys : dict[str,list[str]] = {
        'ic' : ['date' , 'factor_name'],
        'ic_indus' : ['date' , 'factor_name' , 'industry'],
        'group_perf' : ['date' , 'factor_name' , 'group'],
        'weighted_pnl' : ['weight_type' , 'date'],
        'coverage' : ['date'],
        'style_corr': ['date', 'factor_name']}
    def __init__(self , name : str):
        assert name in self.available_stats , f'name {name} is not in {self.available_stats}'
        self.name = name
        self.stats : dict[str,pd.DataFrame] = {}
    
    def __repr__(self):
        return f'{self.__class__.__name__}(name={self.name}, stats={list(self.stats.keys())})'
    
    def __str__(self):
        return self.__repr__()

    @classmethod
    def get_dates(cls , stat : pd.DataFrame) -> np.ndarray:
        if stat.empty:
            return np.array([] , dtype=int)
        if 'date' in stat.index.names:
            return stat.index.get_level_values('date').unique().to_numpy(int)
        else:
            return stat['date'].unique().astype(int)

    @property
    def date(self) -> np.ndarray:
        """
        get the common dates of the stats
        """
        dates = [self.get_dates(stat) for stat in self.stats.values()]
        return common_elements(dates)

    @staticmethod
    def param_to_str(params : dict[str,Any]) -> str:
        return '.'.join([f'{k}={v}' for k , v in params.items()])

    @staticmethod
    def group_perf_params(benchmark, nday=10, lag=2, group_num=10,
                          excess=False, ret_type='close', as_rank=False) -> dict[str, Any]:
        """Use one cache identity for evaluation and resume coverage checks."""
        params = {'bm': str(benchmark), 'n': nday, 'lag': lag, 'gp': group_num,
                  'exc': excess, 'ret': ret_type, 'grouping_version': GROUPING_VERSION}
        if as_rank:
            params['rank'] = True
        return params

    @classmethod
    def match_params(cls , params1 : dict[str,Any] , params2 : dict[str,Any]) -> bool:
        return cls.param_to_str(params1) == cls.param_to_str(params2)

    def update_stat(self , params : dict[str,Any] , stat : pd.DataFrame):
        self.stats[self.param_to_str(params)] = stat

    def append_stat(self , params : dict[str,Any] , stat : pd.DataFrame , keys : list[str] | None = None):
        if stat.empty:
            return
        index_names = [key for key in stat.index.names if key is not None]
        if index_names:
            stat = stat.reset_index(index_names)
        old_stat = self.get_stat(params)
        if not old_stat.empty:
            from src.proj.util.catcher import WarningCatcher
            try:
                with WarningCatcher(['behavior of DataFrame concatenation']):
                    stat = pd.concat([old_stat , stat], ignore_index=True)
            except Exception as e:
                Logger.error(f'Error concatenating stats: {e}')
                Logger.stdout(old_stat)
                Logger.stdout(stat)
                raise
        if keys is None:
            keys = self.unique_keys[self.name]
        if keys:
            stat = stat.drop_duplicates(subset=keys , keep='last').sort_values(by=keys, ignore_index=True)
        self.update_stat(params , stat)

    def get_stat(self , params : dict[str,Any]) -> pd.DataFrame:
        return self.stats.get(self.param_to_str(params) , pd.DataFrame())

    @classmethod
    def stat_dates(cls , stat : pd.DataFrame) -> np.ndarray:
        if stat.empty:
            return np.array([] , dtype=int)
        if 'date' in stat.index.names:
            return stat.index.get_level_values('date').unique().to_numpy(int)
        else:
            return stat['date'].unique().astype(int)

    def dates_not_in_stat(self , params : dict[str,Any] , dates : np.ndarray) -> np.ndarray:
        stat = self.get_stat(params)
        return np.setdiff1d(dates, self.stat_dates(stat))

    def load(self , path : Path) -> int:
        if not path.exists():
            return 0
        assert path.is_dir() , f'path {path} is not a directory'
        files = list(path.glob('*.feather'))
        for file in files:
            self.stats[file.stem] = Load.df(file)
        return len(files)

    def save(self , path : Path) -> int:
        path.mkdir(parents=True , exist_ok=True)
        for name , stat in self.stats.items():
            if self.name in ('ic', 'ic_indus', 'group_perf', 'weighted_pnl') and not stat.empty:
                # A provisional NaN must not certify a completed forward-return window.
                params = dict(field.split('=', 1) for field in name.split('.') if '=' in field)
                if 'n' in params and 'lag' in params:
                    horizon = int(params['n']) + int(params['lag']) - 1
                    cutoff = int(CALENDAR.td(CALENDAR.updated(), -horizon))
                    dates = stat.index.get_level_values('date') if 'date' in stat.index.names else stat['date']
                    stat = stat.loc[dates <= cutoff]
            if stat.index.names == [None] and (stat.empty or 'date' in stat.columns):
                stat = stat.reset_index(drop=True)
            Save.df(stat, path / f'{name}.feather', empty_ok=True, vb_level='never')
        return len(self.stats)

    @classmethod
    def create_cache_factor_stats(cls) -> dict[str,FactorStats]:
        return {name:FactorStats(name) for name in cls.available_stats}

class CacheFactorStats:
    """
    CacheFactorStats class is used to store and manipulate multiple factor statistics
    """
    def __init__(self):
        self.factor_stats = FactorStats.create_cache_factor_stats()

    def __getitem__(self , name : str) -> FactorStats:
        return self.factor_stats[name]

    def load(self , path : Path | None = None, *, refresh_legacy_returns_on: np.ndarray | None = None,
             through: int | None = None):
        if path is None or not path.exists():
            return
        stats_num = sum([factor_stats.load(path.joinpath(factor_stats.name)) for factor_stats in self.factor_stats.values()])
        if refresh_legacy_returns_on is not None and not self['style_corr'].stats:
            # Older snapshots could mark a provisional forward return as complete.
            # Refresh only cross-sections actually supplied by this evaluation.
            for name in ('ic', 'ic_indus', 'group_perf', 'weighted_pnl'):
                family = self[name]
                for key, frame in family.stats.items():
                    if not frame.empty:
                        dates = frame.index.get_level_values('date') if 'date' in frame.index.names else frame['date']
                        family.stats[key] = frame.loc[~dates.isin(refresh_legacy_returns_on)]
        if through is not None:
            for family in self.factor_stats.values():
                for key, frame in family.stats.items():
                    if not frame.empty:
                        dates = frame.index.get_level_values('date') if 'date' in frame.index.names else frame['date']
                        family.stats[key] = frame.loc[dates <= through]
        Logger.success(f'Load {stats_num} Factor Stats from {path}' , vb_level = 'max')
        return self

    def save(self , path : Path | None = None):
        if path is None:
            return
        stats_num = sum([factor_stats.save(path.joinpath(factor_stats.name)) for factor_stats in self.factor_stats.values()])
        Logger.success(f'Save {stats_num} Factor Stats to {path}' , vb_level = 'max')

    def common_dates(self , subsets : list[str] = ['ic' , 'ic_indus' , 'group_perf']) -> np.ndarray:
        dates = [self.factor_stats[subset].date for subset in subsets]
        return common_elements(dates)

    @classmethod
    def saved_dates(cls , path : Base.strPath , subsets : list[str] = ['ic' , 'ic_indus' , 'group_perf'] , 
                    exclude_csi2000 : bool = True,
                    required_group_params : list[dict[str, Any]] | None = None) -> np.ndarray:
        path = Path(path)
        if not path.exists():
            return np.array([] , dtype=int)
        assert path.is_dir() , f'path {path} is not a directory'
        dates : list[np.ndarray] = []
        for name in subsets:
            files = list(path.joinpath(name).glob('*.feather'))
            if name == 'group_perf':
                if required_group_params is not None:
                    files = [path / name / f'{FactorStats.param_to_str(params)}.feather'
                             for params in required_group_params]
                else:
                    # Unversioned and previous-version caches cannot prove coverage.
                    files = [file for file in files
                             if f'grouping_version={GROUPING_VERSION}' in file.stem.split('.')]
                    if not any('rank=True' in file.stem.split('.') for file in files):
                        return np.array([], dtype=int)
            files = [file for file in files
                     if not (exclude_csi2000 and 'bm=csi2000' in file.stem.split('.'))]
            if not files or any(not file.exists() for file in files):
                return np.array([], dtype=int)
            dates.extend(FactorStats.stat_dates(Load.df(file)) for file in files)
        return common_elements(dates)

    @property
    def ic(self) -> FactorStats:
        return self.factor_stats['ic']
    
    @property
    def ic_indus(self) -> FactorStats:
        return self.factor_stats['ic_indus']
    
    @property
    def group_perf(self) -> FactorStats:
        return self.factor_stats['group_perf']
    
    @property
    def weighted_pnl(self) -> FactorStats:
        return self.factor_stats['weighted_pnl']
    
    @property
    def coverage(self) -> FactorStats:
        return self.factor_stats['coverage']

class StockFactor:
    """
    StockFactor class is used to store and manipulate factor data
    factor data can be a pandas DataFrame , a pandas Series , a DataBlock , a StockFactor , or a dictionary of pd.Series
    can include multiple factors

    example:
        factor = StockFactor(factor_data)
        factor.normalize()
        factor.analyze()
        factor.eval_ic()
        factor.eval_group_perf()
    """
    def __new__(cls , factor = None , *args , **kwargs):
        if not isinstance(factor , StockFactor):
            factor = super().__new__(cls)
        cls._factor = factor
        return factor

    def __init__(
        self , factor : pd.DataFrame | pd.Series | DataBlock | StockFactor | dict[int, pd.Series] | None = None , * ,
        normalized : bool | None = None , 
        benchmark : Base.alias.SingleBenchmark = None , 
        cache_factor_stats : CacheFactorStats | None = None ,
        pseudo_date : np.ndarray | None = None ,
        factor_names : Base.alias.NamesType = None
    ):
        if (
            factor is None or
            (isinstance(factor , pd.DataFrame) and factor.empty and factor.columns.difference(['date' , 'secid']).empty) or
            (isinstance(factor , pd.Series) and factor.empty and factor.name is None) or 
            (isinstance(factor , DataBlock) and factor.empty) or
            (isinstance(factor , dict) and len(factor) == 0)
        ):
            assert factor_names is not None , f'factor_names must be provided if factor input (of type {type(factor)}) is empty'
            factor = self.create_empty_df(factor_names)
        
        self.normalized = False
        self.benchmark = None
        self.cache_alpha_models : dict[str,AlphaModel] = {}
        self.cache_benchmark_subsets : dict[str,StockFactor] = {}
        self.cache_factor_stats : CacheFactorStats = CacheFactorStats()
        
        self.update(factor , normalized , benchmark , cache_factor_stats , pseudo_date)

    def __repr__(self):
        format_str = f'{self.__class__.__name__}(normalized={self.normalized},names={self.factor_names},dates={{}})'
        if self.date.size == 0:
            return format_str.format('None')
        else:
            return format_str.format(f'{self.date.size}({self.date.min()}-{self.date.max()})')
    
    def __call__(self , benchmark):
        return self.within(benchmark)

    @classmethod
    def create_empty_df(cls , factor_names : Base.alias.NamesType) -> pd.DataFrame:
        factor_names = Base.ensure_name_list(factor_names , [])
        return pd.DataFrame(columns=['date' , 'secid' , *factor_names])

    @property
    def empty(self) -> bool:
        """return True if the factor is empty"""
        return Base.empty(self.prior_input)

    def update(
        self , factor : pd.DataFrame | pd.Series | DataBlock | StockFactor | dict[int, pd.Series] | None = None , 
        normalized : bool | None = None , benchmark : Base.alias.SingleBenchmark = None ,
        cache_factor_stats : CacheFactorStats | None = None , 
        pseudo_date : np.ndarray | None = None
    ):
        """
        update the factor data
        """
        if factor is not None:
            if isinstance(factor , StockFactor):
                if normalized is not None:
                    assert factor.normalized == normalized , f'normalized must be the same as the original factor : {factor.normalized} != {normalized}'
                if benchmark is not None:
                    assert factor.benchmark == benchmark.name if isinstance(benchmark , Benchmark) else benchmark , f'benchmark must be the same as the original factor : {factor.benchmark} != {benchmark}'
                return factor

            if isinstance(factor , dict):
                factor = pd.concat([(f.to_frame() if isinstance(f , pd.Series) else f).assign(date = d) 
                                    for d , f in factor.items() if not f.empty])
            elif isinstance(factor , pd.Series):
                factor = factor.to_frame()
                
            assert isinstance(factor , (pd.DataFrame , DataBlock)) , f'factor must be a pandas DataFrame or DataBlock , but got {type(factor)} : {factor}'

            if isinstance(factor , pd.DataFrame):
                factor = factor.reset_index().drop(columns=['index'] , errors='ignore')
                if 'date' in factor.columns: 
                    factor = factor.set_index('date' , append=True)
                if 'secid' in factor.columns: 
                    factor = factor.set_index('secid' , append=True)
                if None in factor.index.names:
                    factor = factor.reset_index([None] , drop=True)
                self.input_df = factor
            elif isinstance(factor , DataBlock):
                self.input_blk = factor
            else:
                raise TypeError(f'Unknown factor type: {type(factor)}')

        if normalized is not None:
            self.normalized = normalized

        if benchmark is not None:
            self.benchmark = Benchmark.get_benchmark_name(benchmark)

        if cache_factor_stats is not None:
            assert isinstance(cache_factor_stats , CacheFactorStats) , f'cache_factor_stats must be a CacheFactorStats , but got {type(cache_factor_stats)} : {cache_factor_stats}'
            self.cache_factor_stats = cache_factor_stats

        self.set_pseudo_date(pseudo_date)
        return self

    @cached_property
    def input_df(self) -> pd.DataFrame | None:
        """
        return the input DataFrame of the factor
        """
        return None
    
    @cached_property
    def input_blk(self) -> DataBlock | None:
        """
        return the input DataBlock of the factor
        """
        return None

    def copy(self): 
        """
        return a copy of the factor
        """
        return deepcopy(self)

    def twin(
        self , 
        factor : pd.DataFrame | pd.Series | DataBlock | StockFactor | dict[int, pd.Series] | None = None , 
        normalized : bool | None = None , 
        benchmark : Base.alias.SingleBenchmark = None , 
        cache_factor_stats : CacheFactorStats | None = None , 
        pseudo_date : np.ndarray | None = None ,
    ):
        """make a twin factor with the same everything unless specified otherwise"""
        twin = StockFactor(
            factor = factor if factor is not None else self.prior_input , 
            normalized = normalized if normalized is not None else self.normalized , 
            benchmark = benchmark if benchmark is not None else self.benchmark , 
            cache_factor_stats = cache_factor_stats if cache_factor_stats is not None else self.cache_factor_stats , 
            pseudo_date = pseudo_date if pseudo_date is not None else self.pseudo_date , 
            factor_names = self.factor_names)
        return twin

    def filter_dates(self , dates : Base.alias.DateType = None , exclude = False , inplace = False):
        """
        filter the factor data by dates or other index
        """
        dates = Base.ensure_date(dates)
        if self.empty or dates is None:
            return self
        df = self.frame().query('date not in @dates' if exclude else 'date in @dates')
        if inplace:
            return self.update(df)
        else:
            return self.twin(factor = df)

    def filter_dates_between(self , start : int , end : int , inplace = False):
        """
        filter the factor data by dates between start and end
        """
        dates = self.date
        dates = dates[(dates >= start) & (dates <= end)]
        return self.filter_dates(dates , inplace = inplace)

    def filter_secid(self , secid : Base.alias.SecidType = None , exclude = False , inplace = False):
        secid = Base.ensure_secid(secid)
        if self.empty or secid is None:
            return self
        
        df = self.frame().query('secid not in @secid' if exclude else 'secid in @secid')
        if inplace:
            return self.update(df)
        else:
            return self.twin(factor = df)

    def filter_by(self , step : int = 1):
        """
        filter the factor data by step
        """
        return self.filter_dates(self.date[::step])

    def rename(self , new_name : str | list[str] | dict[str, str] , inplace = True):
        """
        rename the factor data
        """
        if not inplace: 
            self = self.copy()
        if isinstance(new_name , str):
            assert self.factor_num == 1 , f'only one factor is supported for using str for renaming : {self.factor_names}'
            mapping = {self.factor_names[0]:new_name}
        elif isinstance(new_name , list):
            assert len(new_name) == self.factor_num , f'the length of new_name must be equal to the number of factors : {self.factor_names}'
            mapping = {self.factor_names[i]:new_name[i] for i in range(len(new_name))}
        elif isinstance(new_name , dict):
            mapping = new_name
        if self.input_df is not None: 
            self.input_df.rename(columns=mapping , inplace=True)
        if self.input_blk is not None: 
            self.input_blk.rename_feature(mapping)
        return self

    def join(self , *others : StockFactor):
        """
        join the factor with other factors
        """
        df = self.frame()
        for other in others: 
            df = df.join(other.frame() , how = 'outer')
        return StockFactor(df)
    
    def ew(self):
        """
        calculate the equal-weighted factor from multiple factors
        """
        if self.factor_num == 1:
            return self
        else:
            df : seriesAny = self.frame().mean(axis = 1)
            return StockFactor(df.rename('multifactor_ew'))

    def frame(self) -> pd.DataFrame:
        """
        return the factor data as a pandas DataFrame , indexed by [secid, date] or [secid, date, inday]
        """
        prior_input = self.prior_input
        if isinstance(prior_input , DataBlock):
            self.input_df = prior_input.to_dataframe()
            return self.input_df
        else:
            assert prior_input is not None , 'prior_input cannot be None'
            return prior_input
    
    def block(self) -> DataBlock:
        """
        return the factor data as a DataBlock
        """
        prior_input = self.prior_input
        if isinstance(prior_input , DataBlock):
            return prior_input
        else:
            assert prior_input is not None , 'prior_input cannot be None'
            self.input_blk = DataBlock.from_pandas(prior_input)
            return self.input_blk

    @property
    def secid(self) -> np.ndarray: 
        """
        return the unique secid of the factor
        """
        prior_input = self.prior_input
        if isinstance(prior_input , DataBlock):
            return prior_input.secid
        elif prior_input.empty:
            return np.array([])
        else:
            return prior_input.index.get_level_values('secid').unique().to_numpy()

    @property
    def date(self) -> np.ndarray:
        """
        return the unique date of the factor
        """
        return self.data_date if self.pseudo_date is None else self.pseudo_date

    @property
    def data_date(self) -> np.ndarray:
        prior_input = self.prior_input
        if isinstance(prior_input , DataBlock):
            return prior_input.date
        elif prior_input.empty:
            return np.array([])
        else:
            return prior_input.index.get_level_values('date').unique().to_numpy()

    @cached_property
    def pseudo_date(self) -> np.ndarray | None:
        """
        return the pseudo date of the factor
        """
        return None

    def set_pseudo_date(self , pseudo_date : np.ndarray | None = None):
        """
        return a factor with the pseudo date
        """
        if pseudo_date is not None and not np.array_equal(self.data_date , pseudo_date):
            Logger.alert1(f'Setting {self} pseudo date to {pseudo_date}' , indent = 1 , vb_level = 'max')
            Logger.alert1(f'Original date : {self.data_date}' , indent = 1 , vb_level = 'max')
            self.pseudo_date = pseudo_date
        return self
        
    @property
    def factor_names(self) -> np.ndarray:
        """
        return the factor names of the factor
        """
        prior_input = self.prior_input
        if isinstance(prior_input , DataBlock):
            return prior_input.feature
        else:
            return prior_input.columns.to_numpy()
        
    @property
    def factor_num(self) -> int:
        """
        return the number of factors
        """
        return self.prior_input.shape[-1]

    @property
    def prior_input(self) -> pd.DataFrame | DataBlock:
        """
        return the prior input of the factor (DataFrame or DataBlock that is init with)
        """
        if self.input_df is not None:
            return self.input_df
        else:
            assert self.input_blk is not None , 'input_blk and input_df cannot be both None'
            return self.input_blk

    @classmethod
    def random(cls) -> StockFactor:
        """
        return a random factor
        """
        secid = DATAVENDOR.secid(20241231)
        prior_input = pd.DataFrame({'secid' : secid, 'random_factor' : np.random.randn(len(secid)) , 'date' : 20241231})
        return cls(prior_input)
        
    @classmethod
    def Load(cls , factor_name : str , date : int):
        """
        load the factor data from the database by factor name and date
        """
        df = DB.load('factor' , factor_name , date).assign(date = date)
        return cls(df)

    @classmethod
    def Loads(
        cls , factor_name : str , start : int | None = None , end : int | None = None , 
        dates : Base.alias.DateType = None):
        """
        load the factor data from the database by factor name and date range
        """
        df = DB.loads('factor' , factor_name , dates = dates , start=start , end=end)
        return cls(df)
        
    def select(self , secid : Base.alias.SecidType = None , date : Base.alias.DateType = None , factor_name : Base.alias.NamesType = None):
        """
        select the factor data by secid , date , factor name
        """
        prior_input = self.prior_input
        if isinstance(prior_input , pd.DataFrame):
            df = prior_input.reset_index()
            date = Base.ensure_date(date)
            secid = Base.ensure_secid(secid)
            factor_name = Base.ensure_name_list(factor_name)
            if date is not None:  
                df = df.query('date in @date')
            if secid is not None: 
                df = df.query('secid in @secid')
            df = df.set_index(['date' , 'secid'])
            if factor_name is not None: 
                df = df[factor_name]
            return self.twin(factor = df)
        else:
            return self.twin(factor = prior_input.align(secid , date , factor_name))

    def within(self , benchmark : Base.alias.SingleBenchmark , use_cache = True) -> StockFactor:
        """
        use benchmark to mask factor , only keep the factors that are in the benchmark
        """
        bench = Benchmark.to_benchmark(benchmark)
        if not bench: 
            return self
        assert isinstance(bench , Benchmark) , bench
        if bench.name not in self.cache_benchmark_subsets or not use_cache:
            factor_input = bench(self.prior_input) if bench else self.prior_input
            subset = self.twin(factor = factor_input , benchmark = bench.name)
            self.cache_benchmark_subsets[bench.name] = subset
        return self.cache_benchmark_subsets[bench.name]

    def alpha_model(self , normalize : bool = False , new_name : str | None = None , direction : int = 1) -> AlphaModel:
        """
        transform the factor to alpha model , only one factor is supported
        """
        assert len(self.factor_names) == 1 , f'only one factor is supported for alpha model , but got {len(self.factor_names)}'
        if normalize:
            self = self.normalize(inplace=True)
        alpha_model = self.get_cached_alpha_model(self.factor_names[0] , use_cache = not new_name and direction > 0)
        if new_name:
            alpha_model.rename(new_name)
        if direction < 0:
            alpha_model = alpha_model.reverse()
        return alpha_model
    
    def alpha_models(self , normalize : bool = False , direction : int = 1) -> list[AlphaModel]:
        """
        transform the factor to alpha model , only one factor is supported
        """
        if normalize:
            self = self.normalize(inplace=True)
        alpha_models : list[AlphaModel] = []
        for name in self.factor_names:
            alpha_model = self.get_cached_alpha_model(name , use_cache = direction > 0)
            if direction < 0:
                alpha_model = alpha_model.reverse()
            alpha_models.append(alpha_model)
        return alpha_models

    def get_cached_alpha_model(self , name : str , use_cache = True) -> AlphaModel:
        """
        transform the factor to alpha model , only one factor is supported
        """
        if name not in self.cache_alpha_models or not use_cache:
            self.cache_alpha_models[name] = self._get_alpha_model(name)
        return self.cache_alpha_models[name]

    def risk_model(self , load = True):
        """
        load the risk model for the factor
        """
        return RISK_MODEL.load_models(self.date) if load else RISK_MODEL

    def universe(self , name : str = 'top-1000' , load = True):
        """
        get the universe for the factor
        """
        univ = Universe(name)
        univ.get(self.date if load else None)
        return univ

    def within_benchmarks(self , load = True):
        """
        pre-load benchmarked factors
        """
        return [self.within(bm) for bm in Benchmark.TESTS]

    def day_returns(self , load = True):
        """
        get the daily quotes for the factor
        """
        return DATAVENDOR.get_quotes_block(self.data_date if load else None , extend = 60)

    def day_quotes(self , load = True):
        """
        get the daily quotes for the factor
        """
        return DATAVENDOR.TRADE.loads(self.data_date if load else None , 'trd')

    def _get_alpha_model(self , name : str):
        """
        update the alpha models
        """
        assert name in self.factor_names , f'{name} is not in the factor names : {self.factor_names}'
        df = self.frame()
        return AlphaModel.from_dataframe(df[~df.index.duplicated(keep='first')][name] , name)

    def frame_with_cols(self , indus = False , fut_ret = False , ffmv = False ,
                        nday : int = 10 , lag : int = 2 , ret_type : Base.lit.ReturnType = 'close' ,
                        valid_fut_ret = True , dates : Base.alias.DateType = None) -> pd.DataFrame:
        """
        return the factor data with additional columns
        """
        df = self.frame()
        dates = Base.ensure_date(dates)
        if dates is not None:
            df = self._slice_frame_dates(df , dates)
        if df.empty:
            return df
        if indus:   
            df = append_indus(df)
        if fut_ret: 
            df = append_fut_ret(df , nday , lag , ret_type)
            if valid_fut_ret:
                df['effective'] = df['ret'].notna()
                df['effective_date'] = df.groupby(['date'])['effective'].transform('any')
                df = df.query('effective_date').drop(columns=['effective' , 'effective_date'])
        if ffmv:    
            df = append_ffmv(df)
        return df

    def _slice_frame_dates(self , df : pd.DataFrame , dates : np.ndarray) -> pd.DataFrame:
        """Filter *df* to *dates* whether ``date`` is a column or an index level."""
        if df.empty:
            return df
        if 'date' in df.columns:
            return df[df['date'].isin(dates)]
        if 'date' in df.index.names:
            return df.loc[df.index.get_level_values('date').isin(dates)]
        return df

    def _slice_stat_by_date(self , stat : pd.DataFrame) -> pd.DataFrame:
        """Keep cached stats whose date is in ``self.date``.

        ``FactorStats.get_stat`` returns a schemaless empty frame on cache miss.
        ``DataFrame.query('date in ...')`` then raises ``UndefinedVariableError``
        because ``date`` is neither a column nor a local name.
        """
        if stat.empty:
            return stat
        dates = self.date
        if 'date' in stat.columns:
            return stat[stat['date'].isin(dates)]
        if 'date' in stat.index.names:
            return stat.loc[stat.index.get_level_values('date').isin(dates)]
        return stat

    def eval_ic(self , nday : int = 10 , lag : int = 2 , ic_type  : Base.lit.ICType = 'spearman' ,
                ret_type : Base.lit.ReturnType = 'close' , use_cache = True , all_dates = False) -> pd.DataFrame:
        """
        evaluate the IC of the factor
        """
        params = {'bm' : str(self.benchmark) , 'n' : nday , 'lag' : lag , 'ic' : ic_type , 'ret' : ret_type}
        calc_dates = self.cache_factor_stats.ic.dates_not_in_stat(params , self.date) if use_cache else self.date
        if len(calc_dates) > 0:
            df = self.frame_with_cols(fut_ret = True , nday = nday , lag = lag , ret_type = ret_type , dates = calc_dates)
            grouped = df.groupby(by=['date'], as_index=True)
            def df_ic(subdf : pd.DataFrame , **kwargs):
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore', message='An input array is constant; the correlation coefficient is not defined' , category=RuntimeWarning)
                    warnings.filterwarnings('ignore', message='invalid value encountered in divide' , category=RuntimeWarning)
                    return subdf[self.factor_names].corrwith(subdf['ret'], method=ic_type)
            ic = grouped.apply(df_ic , include_groups = False).rename_axis('factor_name',axis='columns')
            self.cache_factor_stats.ic.append_stat(params , ic , keys = ['date'])
        stat = self.cache_factor_stats.ic.get_stat(params)
        if 'date' in stat.columns:
            stat = stat.set_index('date').rename_axis(columns='factor_name')
        return stat if all_dates else self._slice_stat_by_date(stat)
    
    def eval_ic_indus(self , nday : int = 10 , lag : int = 2 , ic_type  : Base.lit.ICType = 'spearman' ,
                      ret_type : Base.lit.ReturnType = 'close' , use_cache = True , all_dates = False) -> pd.DataFrame:
        """
        evaluate the IC of the factor by industry
        """
        params = {'bm' : str(self.benchmark) , 'n' : nday , 'lag' : lag , 'ic' : ic_type , 'ret' : ret_type}
        calc_dates = self.cache_factor_stats.ic_indus.dates_not_in_stat(params , self.date) if use_cache else self.date
        if len(calc_dates) > 0:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message='.*correlation coefficient is not defined.*')
                df = self.frame_with_cols(indus = True , fut_ret = True , nday = nday , lag = lag , ret_type = ret_type , dates = calc_dates)
                def df_ic(subdf : pd.DataFrame , **kwargs):
                    return subdf[self.factor_names].corrwith(subdf['ret'], method=ic_type)
                ic = df.groupby(['date' , 'industry']).apply(df_ic , include_groups = False).\
                    rename_axis('factor_name',axis='columns').reset_index(drop=False).\
                    melt(id_vars = ['date' , 'industry'] , var_name = 'factor_name' , value_name = 'ic_indus')
            self.cache_factor_stats.ic_indus.append_stat(params , ic , keys = ['date' , 'industry'])
        stat = self.cache_factor_stats.ic_indus.get_stat(params)
        return stat if all_dates else self._slice_stat_by_date(stat)
    
    @staticmethod
    def _eval_group_perf(df : pd.DataFrame , factors , group_num : int = 10 , excess = False , direction : int = 1 ,
                         as_rank : bool = False) -> pd.DataFrame:
        """
        evaluate the group performance df , columns must have : ['ret' , *factors]
        """
        empty = pd.DataFrame(columns=['date' , 'group' , 'factor_name' , 'group_ret'])
        if df.empty:
            return empty
        kwargs = {'x_cols' : factors , 'y_name' : 'ret' , 'group_num' : group_num , 'excess' : excess ,
                  'include_groups' : False , 'direction' : direction , 'as_rank' : as_rank}
        df = df.groupby('date').apply(eval_grp_avg , **kwargs)
        if df.empty:
            return empty
        df = df.melt(var_name='factor_name' , value_name='group_ret' , ignore_index=False).sort_values(['date','factor_name']).reset_index()
        return df

    def eval_group_perf(self , nday : int = 10 , lag : int = 2 , group_num : int = 10 , excess = False , 
                        ret_type : Base.lit.ReturnType = 'close' , use_cache = True , all_dates = False ,
                        as_rank : bool = False) -> pd.DataFrame:
        """
        evaluate the group performance of the factor
        """
        params = FactorStats.group_perf_params(
            self.benchmark, nday, lag, group_num, excess, ret_type, as_rank)
        needed = self.cache_factor_stats.group_perf.dates_not_in_stat(params , self.date) if use_cache else self.date
        # pseudo_date can outrun loaded data (resume only keeps the last date);
        # never request group stats for dates that are not actually in the frame.
        calc_dates = np.intersect1d(np.asarray(needed) , self.data_date)
        if len(calc_dates) > 0:
            df = self.frame_with_cols(fut_ret = True , nday = nday , lag = lag , ret_type = ret_type , dates = calc_dates)
            df = self._eval_group_perf(df , self.factor_names , group_num , excess , as_rank = as_rank)
            if not df.empty:
                df['start'] = CALENDAR.offset(df['date'] , lag , 'td')
                df['end']   = CALENDAR.offset(df['date'] , lag + nday - 1 , 'td')
                self.cache_factor_stats.group_perf.append_stat(params , df , keys = ['date' , 'factor_name' , 'group'])
        stat = self.cache_factor_stats.group_perf.get_stat(params)
        return stat if all_dates else self._slice_stat_by_date(stat)
    
    def eval_weighted_pnl(
        self , nday : int = 10 , lag : int = 2 , group_num : int = 10 ,
        ret_type : Base.lit.ReturnType = 'close' , direction : DirectionType = 0 ,
        use_cache = True , all_dates = False
    ) -> pd.DataFrame:
        """
        evaluate the weighted pnl of the factor
        """
        params = {'bm' : str(self.benchmark) , 'n' : nday , 'lag' : lag , 'gp' : group_num , 'ret' : ret_type , 'sign' : direction}
        calc_dates = self.cache_factor_stats.weighted_pnl.dates_not_in_stat(params , self.date) if use_cache else self.date
        if len(calc_dates) > 0:
            df = self.frame_with_cols(fut_ret=True , nday=nday , lag=lag , ret_type=ret_type , dates=calc_dates)
            dr = np.sign(df.corr().loc['ret'].drop('ret')) if direction == 0 else direction

            dfs : list[pd.DataFrame] = []
            for wt in ['long' , 'long_short' , 'short']:
                kwargs = {'weight_type' : wt , 'direction' : dr , 'group_num' : group_num , 'include_groups' : False}
                df_wt = df.groupby('date').apply(eval_weighted_pnl, **kwargs).\
                    reset_index().melt(id_vars=['date'],var_name='factor_name',value_name='ret').assign(weight_type = wt)
                dfs.append(df_wt)

            pnl = pd.concat(dfs).set_index(['weight_type' , 'date'])
            self.cache_factor_stats.weighted_pnl.append_stat(params , pnl , keys = ['weight_type' , 'date'])
        stat = self.cache_factor_stats.weighted_pnl.get_stat(params)
        if {'weight_type', 'date'}.issubset(stat.columns):
            stat = stat.set_index(['weight_type', 'date'])
        return stat if all_dates else self._slice_stat_by_date(stat)

    def coverage(self , benchmark : Base.alias.SingleBenchmark = None , use_cache = True , all_dates = False) -> pd.DataFrame:
        """
        evaluate the coverage of the factor by benchmark
        """
        bench = Benchmark.to_benchmark(benchmark)
        assert isinstance(bench , Benchmark) , bench
        params = {'bm' : bench.name}
        calc_dates = self.cache_factor_stats.coverage.dates_not_in_stat(params , self.date) if use_cache else self.date
        if len(calc_dates) > 0:
            factor = self.within(bench)
            benchmark_size = pd.Series(bench.sec_num(calc_dates) , index = calc_dates)
            coverage = factor.frame().groupby('date').apply(lambda x:x.dropna().count(numeric_only=True))
            for factor_name in coverage:
                coverage[factor_name] = (coverage[factor_name] / benchmark_size).clip(0 , 1)
            self.cache_factor_stats.coverage.append_stat(params , coverage , keys = ['date'])
        stat = self.cache_factor_stats.coverage.get_stat(params)
        if 'date' in stat.columns:
            stat = stat.set_index('date')
        return stat if all_dates else self._slice_stat_by_date(stat)

    def time_series_stats(self , nday : int = 1 , lag : int = 1) -> pd.DataFrame:
        """
        evaluate the period time series stats of the factor
        """
        ic = self.eval_ic(nday, lag , ic_type = 'pearson').rename(columns = lambda x:f'ic')
        rankic = self.eval_ic(nday, lag , ic_type = 'spearman').rename(columns = lambda x:f'rankic')
        gp = _pivot_named_stat(self.eval_group_perf(nday, lag) , value = 'group_ret' , column = 'group' , prefix = 'group@')
        ii = _pivot_named_stat(self.eval_ic_indus(nday, lag) , value = 'ic_indus' , column = 'industry' , prefix = 'ic_indus@')
        cv = self.coverage().rename(columns = lambda x:f'coverage')
        out = ic.join(rankic).join(gp).join(ii).join(cv)
        if out.empty:
            return pd.DataFrame(columns=['date'])
        return out.reset_index(drop=False)

    def daily_stats(self) -> pd.DataFrame:
        """
        evaluate the daily stats of the factor
        """
        return self.time_series_stats(1, 1)

    def weekly_stats(self) -> pd.DataFrame:
        """
        evaluate the weekly stats of the factor
        """
        return self.time_series_stats(5, 1)
    
    def normalize(self , fill_method : Base.lit.FactorFillNanMethod = 'drop' ,
                  weighted_whiten = False , order : tuple[str,...] = ('fillna' , 'winsor' , 'whiten') , inplace = False):
        """
        normalize the factor data by fill method , weighted whiten , and winsorize
        can specify the order of the steps
        """
        if not order:
            return self
        df = normalize_df(self.frame() , fill_method = fill_method , weighted_whiten = weighted_whiten , order = order)
        if inplace:
            return self.update(df , normalized = True)
        else:
            return self.twin(factor = df , normalized = True)
    
    def select_analytic(self , task_name : str , **kwargs):
        """
        select the analytic task by task name
        """
        from src.res.factor.analytic import FactorPerfTest

        match_task = [task for task in FactorPerfTest.TASK_LIST if task.match_name(task_name)]
        assert match_task and len(match_task) <= 1 , f'no match or duplicate match tasks : {task_name}'
        task , task_name = match_task[0] , match_task[0].__name__
        if not hasattr(self , 'analytic_tasks'): 
            self.analytic_tasks = {}
        if task_name not in self.analytic_tasks: 
            self.analytic_tasks[task_name] = task(**kwargs)
        return self.analytic_tasks[task_name]

    def analyze(
        self , task_name : str , 
        nday : int = 5 , plot = True , display = True , **kwargs
    ):
        """
        analyze the factor by task name (only one task is supported)
        access by self.analytic_tasks[task_name]
        can choose task name from :
        'FrontFace', 'Coverage' , 'IC_Curve', 'IC_Indus',
        'IC_Year','IC_Benchmark','IC_Monotony','PnL_Curve',
        'Style_Corr','Group_Curve','Group_Decay','Group_IR_Decay',
        'Group_Year','Distrib_Curve'
        """
        task = self.select_analytic(task_name ,  nday = nday , **kwargs)
        task.calc(self)
        if plot: 
            task.plot(show = display)
        return self

    def fast_analyze(self , task_list : list[str] | None = None , nday : int = 5 , **kwargs):
        """
        fast analyze the factor
        default task list is ['FrontFace', 'Coverage' , 'IC_Curve', 'IC_Benchmark','IC_Monotony','Style_Corr']
        access by self.analytic_tasks[task_name]
        """
        if task_list is None:
            task_list = ['FrontFace', 'Coverage' , 'IC_Curve', 'IC_Benchmark','IC_Monotony','Style_Corr']
        for task_name in task_list: 
            self.analyze(task_name , nday = nday , **kwargs)
        return self

    def full_analyze(self , nday : int = 5 , **kwargs):
        """
        full analyze the factor , 
        default task list is ['FrontFace', 'Coverage' , 'IC_Curve', 'IC_Decay', 'IC_Indus',
                     'IC_Year','IC_Benchmark','IC_Monotony','PnL_Curve',
                     'Style_Corr','Group_Curve','Group_Decay','Group_IR_Decay',
                     'Group_Year','Distrib_Curve']
        access by self.analytic_tasks[task_name]
        """
        task_list = ['FrontFace', 'Coverage' , 'IC_Curve', 'IC_Decay', 'IC_Indus',
                     'IC_Year','IC_Benchmark','IC_Monotony','PnL_Curve',
                     'Style_Corr','Group_Curve','Group_Decay','Group_IR_Decay',
                     'Group_Year','Distrib_Curve']
        for task_name in task_list: 
            self.analyze(task_name , nday = nday , **kwargs)
        return self

    @staticmethod
    def fillna(df : pd.DataFrame , fill_method : Base.lit.FactorFillNanMethod = 'drop') -> pd.DataFrame:
        """
        fill na values of the factor data
        """
        return fillna(df , fill_method = fill_method)

    @staticmethod
    def normalize_df(df : pd.DataFrame , fill_method : Base.lit.FactorFillNanMethod = 'drop' ,
                    weighted_whiten = False , order = ['fillna' , 'winsor' , 'whiten'] , inplace = False):
        """
        normalize the dataframe factor data by fill method , weighted whiten , and winsorize
        can specify the order of the steps
        """
        return normalize_df(df , fill_method = fill_method , weighted_whiten = weighted_whiten , order = order)
