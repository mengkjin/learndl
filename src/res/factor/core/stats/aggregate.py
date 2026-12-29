"""
Aggregate statistical functions for Factor Model Portfolio
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from typing import TypeAlias
from src.proj import CALENDAR

from src.res.portfolio.aggregate import (
    eval_ret_stats, eval_year_ret, eval_recent_ret, eval_period_ret, eval_period_ret_multi,
)

__all__ = [
    'eval_ret_stats' , 'eval_year_ret' , 'eval_recent_ret' , 'eval_period_ret' ,
    'eval_ic_stats' , 'eval_year_ic' , 'eval_recent_ic' , 'eval_period_ic' ,
    'eval_period_ret_multi' , 'eval_period_ic_multi', 'InputDataType'
]

InputDataType : TypeAlias = pd.DataFrame | pd.Series | np.ndarray

def _get_ic_df(*input : InputDataType):
    """
    input: from input transform to return df with date and ret
    input can be:
    - pd.DataFrame with date and ret
    - tuple of (date , ret)
    """

    if len(input) == 2:
        d , ic = input
        assert len(d) == len(ic) , 'dates and ic must have the same length'
        return pd.DataFrame({'date' : d , 'ic' : ic})
    elif len(input) == 1:
        if isinstance(input[0] , pd.DataFrame):
            if 'ic' in input[0].columns:
                return input[0].loc[:,['date' , 'ic']]
            elif len(input[0].columns) == 2:
                ic_col = input[0].columns.drop('date').item()
                return input[0].loc[:,['date' , ic_col]].rename(columns = {ic_col : 'ic'})
            else:
                raise ValueError('ic column must be present in the DataFrame or the DataFrame must have only two columns')
        else:
            d , ic = input[0]
            assert len(d) == len(ic) , 'dates and ic must have the same length'
            return pd.DataFrame({'date' : d , 'ic' : ic})
    else:
        raise ValueError('input must be a pd.DataFrame or a tuple of (date , ic)')

def eval_ic_stats(*input : InputDataType) -> pd.Series:
    ic = _get_ic_df(*input)
    if ic.empty:
        return pd.Series()
    start = ic['date'].min()
    end = ic['date'].max()
    datas = [
        ('Start' , str(start)),
        ('End' , str(end)),
        ('Avg' , f'{ic['ic'].mean() * 100:.2f}%'),
        ('Sum' , f'{ic['ic'].sum():.2f}'),
        ('Std' , f'{ic['ic'].std() * 100:.2f}%'),
        ('T' , f'{((ic['ic'].mean() / ic['ic'].std()) * (len(ic['date'].unique())**0.5)):.2f}'),
        ('IR' , f'{((ic['ic'].mean() / ic['ic'].std()) * ((240 / 10)**0.5)):.2f}'),
    ]
    return pd.DataFrame(datas , columns = ['period' , 'ic']).set_index('period')['ic']

def eval_year_ic(*input : InputDataType) -> pd.Series:
    ic = _get_ic_df(*input)
    if ic.empty:
        return pd.Series()
    df = ic.assign(period = ic['date'] // 10000).groupby('period')['ic'].mean().reset_index(drop = False)
    df['period'] = 'Y' + df['period'].astype(str)
    df['ic'] = df['ic'].apply(lambda x : f'{x * 100:.2f}%')
    return df.set_index('period')['ic']

def eval_recent_ic(*input : InputDataType , end : int = -1) -> pd.Series:
    ic = _get_ic_df(*input)
    if ic.empty:
        return pd.Series()
    
    if end <= 0:
        if end == 0:
            end = -1
        end = ic['date'].nlargest(-end).min()

    period_names = {'d' : 'Last Day' , 'w' : 'Last Week' , 'm' : 'Last Month' , 'q' : 'Last Qtr' , 'y' : 'Last Year'}
    datas = []
    for period , name in period_names.items():
        start , end = CALENDAR.cd_start_end(end , 1 , period) # noqa
        datas.append((name , ic.query('date <= @end and date >= @start')['ic'].mean()))
    
    df = pd.DataFrame(datas , columns = ['period' , 'ic'])
    df['ic'] = df['ic'].apply(lambda x : f'{x * 100:.2f}%')
    return df.set_index('period')['ic']

def eval_period_ic(*input : InputDataType , end : int = -1) -> pd.Series:
    basic_stats = eval_ic_stats(*input)
    year_ic = eval_year_ic(*input)
    recent_ic = eval_recent_ic(*input , end = end)
    return pd.concat([basic_stats , year_ic , recent_ic])

def eval_period_ic_multi(inputs : dict | pd.DataFrame , end : int = -1) -> pd.DataFrame:
    """
    get the period ic of multiple inputs
    inputs can be a dict of (name , (date , ic)) or a pd.DataFrame with date and ic columns
    example:
        dates = CALENDAR.range(20240101 , 20251231 , 'td')
        ic1 = np.random.randn(len(dates)) / 100
        ic2 = np.random.randn(len(dates)) / 100
        df0 = eval_period_ic_multi({'ic1' : (dates , ic1) , 'ic2' : (dates , ic2)})
        df1 = eval_period_ic_multi(pd.DataFrame({'date' : dates , 'ic1' : ic1 , 'ic2' : ic2}))
    """
    if isinstance(inputs , pd.DataFrame):
        assert 'date' in inputs.columns , f'inputs must contain date and ic columns , got {inputs.columns}'
        names = inputs.columns.drop(['date'])
        dfs = {name : eval_period_ic(inputs.loc[:,['date' , name]] , end = end) for name in names}
    else:
        dfs = {name : eval_period_ic(inputs[name] , end = end) for name in inputs}
    df = pd.concat(dfs , axis = 1)
    index0 = ['Start' , 'End' , 'Avg' , 'Sum' , 'Std' , 'T' , 'IR']
    index2 = ['Last Day' , 'Last Week' , 'Last Month' , 'Last Qtr' , 'Last Year']
    index1 = sorted(set(df.index.tolist()) - set(index0) - set(index2))
    return df.reindex(index = index0 + index1 + index2)
