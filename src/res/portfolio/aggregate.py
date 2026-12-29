"""
Aggregate statistical functions for portfolio returns
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from typing import TypeAlias
from src.proj import CALENDAR

__all__ = [
    'eval_ret_stats' , 'eval_year_ret' , 'eval_recent_ret' , 'eval_period_ret' ,
    'eval_period_ret_multi' , 'InputDataType'
]

InputDataType : TypeAlias = pd.DataFrame | pd.Series | np.ndarray

def _get_ret_df(*input : InputDataType):
    """
    input: from input transform to return df with date and ret
    input can be:
    - pd.DataFrame with date and ret
    - tuple of (date , ret)
    """

    if len(input) == 2:
        d , r = input
        assert len(d) == len(r) , 'dates and ret must have the same length'
        return pd.DataFrame({'date' : d , 'ret' : r})
    elif len(input) == 1:
        if isinstance(input[0] , pd.DataFrame):
            if 'ret' in input[0].columns:
                return input[0].loc[:,['date' , 'ret']]
            elif len(input[0].columns) == 2:
                ret_col = input[0].columns.drop('date').item()
                return input[0].loc[:,['date' , ret_col]].rename(columns = {ret_col : 'ret'})
            else:
                raise ValueError('ret column must be present in the DataFrame or the DataFrame must have only two columns')
        else:
            d , r = input[0]
            assert len(d) == len(r) , 'dates and ret must have the same length'
            return pd.DataFrame({'date' : d , 'ret' : r})
    else:
        raise ValueError('input must be a pd.DataFrame or a tuple of (date , ret)')

def _period_ret(r : pd.Series):
    """calculate the period return"""
    r = r + 1
    return np.prod(r) - 1

def eval_ret_stats(*input : InputDataType) -> pd.Series:
    ret = _get_ret_df(*input)
    if ret.empty:
        return pd.Series()
    start = ret['date'].min()
    end = ret['date'].max()
    total_days = CALENDAR.diff_days(start , end , 'cd') + 1
    total_return = _period_ret(ret['ret'])
    annualized_return = (1 + total_return) ** (365 / total_days) - 1
    datas = [
        ('Start' , str(start)),
        ('End' , str(end)),
        ('Total' , f'{total_return * 100:.2f}%'),
        ('Annual' , f'{annualized_return * 100:.2f}%'),
    ]
    return pd.DataFrame(datas , columns = ['period' , 'ret']).set_index('period')['ret']

def eval_year_ret(*input : InputDataType) -> pd.Series:
    ret = _get_ret_df(*input)
    if ret.empty:
        return pd.Series()
    df = ret.assign(period = ret['date'] // 10000).groupby('period')['ret'].apply(_period_ret).reset_index(drop = False)
    df['period'] = 'Y' + df['period'].astype(str)
    df['ret'] = df['ret'].apply(lambda x : f'{x * 100:.2f}%')
    return df.set_index('period')['ret']

def eval_recent_ret(*input : InputDataType , end : int = -1) -> pd.Series:
    ret = _get_ret_df(*input)
    if ret.empty:
        return pd.Series()

    if end <= 0:
        if end == 0:
            end = -1
        end = ret['date'].nlargest(-end).min()

    period_names = {'d' : 'Last Day' , 'w' : 'Last Week' , 'm' : 'Last Month' , 'q' : 'Last Qtr' , 'y' : 'Last Year'}
    datas = []
    for period , name in period_names.items():
        start , end = CALENDAR.cd_start_end(end , 1 , period) # noqa
        datas.append((name , _period_ret(ret.query('date <= @end and date >= @start')['ret'])))

    df = pd.DataFrame(datas , columns = ['period' , 'ret'])
    df['ret'] = df['ret'].apply(lambda x : f'{x * 100:.2f}%')
    return df.set_index('period')['ret']

def eval_period_ret(*input : InputDataType , end : int = -1) -> pd.Series:
    basic_stats = eval_ret_stats(*input)
    year_ret = eval_year_ret(*input)
    recent_ret = eval_recent_ret(*input , end = end)
    return pd.concat([basic_stats , year_ret , recent_ret])

def eval_period_ret_multi(inputs : dict | pd.DataFrame , end : int = -1) -> pd.DataFrame:
    """
    get the period return of multiple inputs
    inputs can be a dict of (name , (date , ret)) or a pd.DataFrame with date and ret columns
    example:
        dates = CALENDAR.range(20240101 , 20251231 , 'td')
        ret1 = np.random.randn(len(dates)) / 100
        ret2 = np.random.randn(len(dates)) / 100
        df0 = eval_period_ret_multi({'ret1' : (dates , ret1) , 'ret2' : (dates , ret2)})
        df1 = eval_period_ret_multi(pd.DataFrame({'date' : dates , 'ret1' : ret1 , 'ret2' : ret2}))
    """
    if isinstance(inputs , pd.DataFrame):
        assert 'date' in inputs.columns , f'inputs must contain date and ret columns , got {inputs.columns}'
        names = inputs.columns.drop(['date'])
        dfs = {name : eval_period_ret(inputs.loc[:,['date' , name]] , end = end) for name in names}
    else:
        dfs = {name : eval_period_ret(inputs[name] , end = end) for name in inputs}
    return pd.concat(dfs , axis = 1)
