"""Tushare fetchers for index data: index weights and daily index quotes."""
# do not use relative import in this file because it will be running in top-level directory
from __future__ import annotations
import pandas as pd
from typing import Any

from src.data.download.tushare.basic import InfoFetcher , DayFetcher ,MonthFetcher , RollingFetcher , TimeSeriesFetcher , TS
from src.proj import DB , CALENDAR , PATH , Load , Dates , Base
from src.proj.db.io.output_lock import output_lock

__all__ = [
    'IndexBasic' , 'IndexDaily' , 'ZXIndexDaily' , 'THSConcept' , 
    'CSI300Weight' , 'CSI500Weight' , 'CSI800Weight' , 'CSI1000Weight' , 'CSI2000Weight']

def index_weight_get_data(instance : RollingFetcher , index_code , start , end , limit = 4000):
    """get index weight data by iterate fetch"""
    assert start is not None and end is not None , 'start and end must be provided'
    df = instance.iterate_fetch(instance.api.index_weight , limit = limit , max_fetch_times = 500 , index_code=index_code , 
                                start_date = str(start) , end_date = str(end))
    if df.empty: 
        return df
    df = TS.code_to_secid(df , 'con_code').rename(columns={'trade_date':instance.ROLLING_DATE_COL})
    df = df.sort_values([instance.ROLLING_DATE_COL ,'weight'] , ascending=False)
    df['weight'] = df.groupby(instance.ROLLING_DATE_COL)['weight'].transform(lambda x: x / x.sum())
    return df

class IndexBasic(InfoFetcher):
    """index basic infomation"""
    DB_KEY = 'index_basic'
    UPDATE_FREQ = 'w'

    def get_data(self , date):
        markets = ['MSCI-MSCI指数' , 'CSI-中证指数' , 'SSE-上交所指数' , 'SZSE-深交所指数' , 'CICC-中金指数' , 'SW-申万指数' , 'OTH-其他指数']
        
        dfs : list[pd.DataFrame] = []
        for market in markets:
            df = self.iterate_fetch(self.api.index_basic , limit = 5000 , exchange=market.split('-')[0])
            dfs.append(df)

        df = pd.concat([d for d in dfs if not d.empty], ignore_index=True).drop_duplicates(ignore_index=True)
        return df

class IndexDaily(TimeSeriesFetcher):
    """
    index daily quotes
    000016.SH: 上证50指数
    000300.SH: 沪深300指数
    000905.SH: 中证500指数
    000906.SH: 中证800指数
    000852.SH: 中证1000指数
    932000.CSI: 中证2000指数
    000985.CSI: 中证全指指数
    399005.SZ: 中小板指
    399006.SZ: 创业板指
    000688.SH: 科创50指数
    000001.SH: 上证指数
    399001.SZ: 深证成指
    """
    START_DATE = 20100101
    DB_SRC = 'index_daily'
    DB_KEY = 'ignore'
    TARGET_INDEX = [
        '000016.SH' , '000300.SH' , '000905.SH' , '000906.SH' , '000852.SH' , '932000.CSI' , '000985.CSI' , 
        '399005.SZ' , '399006.SZ' , '000688.SH' , '000001.SH' , '399001.SZ']

    def last_update_date(self) -> int:
        target_path = DB.path(self.DB_SRC , self.TARGET_INDEX[-1])
        ldate = PATH.file_modified_date(target_path , self.START_DATE)
        if self.rollback_date: 
            ldate = min(ldate , self.rollback_date)
        return ldate
    
    def get_data(self , index : str , start : int , end : int):
        if start > end:
            return pd.DataFrame()
        if self.rollback_date is not None:
            start = min(start , self.rollback_date)
        df = self.iterate_fetch(self.api.index_daily , limit = 5000 , ts_code = index , start_date = str(start) , end_date = str(end))
        return df

    def target_dates(self) -> Dates:
        """get update dates for rolling fetcher"""
        assert self.UPDATE_FREQ , f'{self.__class__.__name__} UPDATE_FREQ must be set'
        update_to = CALENDAR.update_to(key = 'tushare')
        update = self.updatable(self.last_update_date() , self.UPDATE_FREQ , update_to)
        return Dates(update_to) if update else Dates()

    def update_dates(self , dates : Base.intDates) -> Dates:
        """override TushareFetcher.update_with_dates because rolling fetcher needs get data by ROLLING_SEP_DAYS intervals"""
        dates = Dates(dates)
        if dates.empty:
            return dates
        end = dates.max
        updated_dates = []
        for index in self.TARGET_INDEX:
            path = DB.path(self.DB_SRC , index)
            old_df = pd.DataFrame()
            start = self.START_DATE
            if path.exists():
                _df = Load.df(path)
                if 'trade_date' in old_df.columns:
                    start = int(old_df['trade_date'].max()) + 1
                    old_df = _df
            df = self.get_data(index , start , end)
            df = pd.concat([old_df , df], ignore_index=True).drop_duplicates(subset=['trade_date']).astype(
                {'trade_date':int}
            ).sort_values('trade_date', ignore_index=True)
            DB.save(df , self.DB_SRC , index , indent = self.indent + 1 , vb_level = self.vb_level + 1)
            updated_dates.extend(df['trade_date'].unique())
        return Dates(updated_dates)

class ZXIndexDaily(DayFetcher):
    """
    index daily quotes
    """
    START_DATE = 20100101
    DB_KEY = 'zx_industry_index'
    SKIP_ON_MACHINES = ('Mathews-Mac' ,)
    
    def get_data(self , date : int , end : int | None = None):
        if end is None:
            end = date
        df = self.iterate_fetch(self.api.ci_daily , limit = 2000 , start_date = str(date) , end_date = str(end))
        if not df.empty:
            df = df.astype({'trade_date':int})
        return df

    def get_zx_index_quotes(self , start : int , end : int):
        """get zx index quotes"""
        date_dfs : dict[Any , pd.DataFrame] = {}
        index_dfs : dict[Any , pd.DataFrame] = {}
        data = self.get_data(start , end)
        if data.empty:
            return date_dfs , index_dfs
        for date , df in data.groupby('trade_date' , group_keys = True):
            date_dfs[date] = df.reset_index(drop=True)
        for index , df in data.groupby('ts_code' , group_keys = True):
            index_dfs[index] = df
        return date_dfs , index_dfs

    def update_dates(self , dates : Base.intDates , step = 25 , **kwargs) -> Dates:
        """update the fetcher given dates"""
        dates = Dates(dates)
        if self.check_server_down(): 
            return dates
        assert step > 0 , f'step must be larger than 0 , got {step}'
        # si = dates.dates[np.arange(dates.size)[::step]]
        # ei = dates.dates[np.arange(dates.size)[step-1::step]]
        # if len(si) != len(ei):
        #     ei = np.concatenate([ei , dates.dates[-1:]])

        # updated_dates = []

        # for start , end in zip(si , ei): 
        #     date_dfs , index_dfs = self.get_zx_index_quotes(start , end)
        #     for date , df in date_dfs.items():
        #         DB.save(df , self.DB_SRC , self.DB_KEY , date = date , indent = self.indent + 1 , vb_level = self.vb_level + 1)
        #         updated_dates.append(date)
        #     for index , df in index_dfs.items():
        #         self.update_index_daily_file(index , df)
        segments = dates.segments(step , require_consecutive = 'td')
        updated_dates = []
        for segment in segments: 
            date_dfs , index_dfs = self.get_zx_index_quotes(segment.min , segment.max)
            for date , df in date_dfs.items():
                with output_lock(DB.path(self.DB_SRC, self.DB_KEY, date)):
                    DB.save(df , self.DB_SRC , self.DB_KEY , date = date , indent = self.indent + 1 , vb_level = self.vb_level + 1)
                updated_dates.append(date)
            for index , df in index_dfs.items():
                self.update_index_daily_file(index , df)
        return Dates(updated_dates)
    
    def update_index_daily_file(self , index : str , df : pd.DataFrame):
        with output_lock(DB.path('index_daily', index)):
            df_old = DB.load('index_daily' , index , vb_level = 'never')
            if not df_old.empty:
                df = pd.concat([df_old.astype({'trade_date':int}) , df]).drop_duplicates('trade_date' , keep = 'last')
            df = df.sort_values('trade_date').reset_index(drop = True)
            DB.save(df , 'index_daily' , index , indent = self.indent + 1 , vb_level = self.vb_level + 5)
    
class THSConcept(MonthFetcher):
    """Tonghuashun Concept"""
    DB_SRC = 'membership'
    DB_KEY = 'concept'
    def get_data(self , date : int):
        df_theme = pd.concat([self.locked_fetch(self.api.ths_index , exchange = 'A', type = 'N') , 
                              self.locked_fetch(self.api.ths_index , exchange = 'A', type = 'TH')]).reset_index(drop=True)
        dfs : list[pd.DataFrame] = []
        for i , ts_code in enumerate(df_theme['ts_code']):
            # self.logger.stdout(i , ts_code)
            df = self.locked_fetch(self.api.ths_member , ts_code = ts_code)
            dfs.append(df)
        df_all = pd.concat([d for d in dfs if not d.empty]).rename(columns={'name':'concept'})
        df_all = df_all.merge(df_theme , on = 'ts_code' , how='left').rename(columns={'ts_code':'index_code'})
        df_all = TS.code_to_secid(df_all , 'code')
        df = df_all.reset_index(drop = True)
        return df
    
class CSI300Weight(RollingFetcher):
    """CSI 300 Weight"""
    START_DATE = 20041231
    DB_SRC = 'benchmark'
    DB_KEY = 'csi300'
    INDEX_CODE = '399300.SZ'
    ROLLING_SEP_DAYS = 250
    ROLLING_BACK_DAYS = 10
    ROLLING_DATE_COL = 'date'
    SAVEING_DATE_COL = False

    def get_data(self , start , end):
        return index_weight_get_data(self , self.INDEX_CODE , start , end)
        
class CSI500Weight(RollingFetcher):
    """CSI 500 Weight"""
    START_DATE = 20041231
    DB_SRC = 'benchmark'
    DB_KEY = 'csi500'
    INDEX_CODE = '000905.SH'
    ROLLING_SEP_DAYS = 250
    ROLLING_BACK_DAYS = 10
    ROLLING_DATE_COL = 'date'
    SAVEING_DATE_COL = False

    def get_data(self , start , end):
        return index_weight_get_data(self , self.INDEX_CODE , start , end)
    
class CSI800Weight(RollingFetcher):
    """CSI 800 Weight"""
    START_DATE = 20041231
    DB_SRC = 'benchmark'
    DB_KEY = 'csi800'
    INDEX_CODE = '000906.SH'
    ROLLING_SEP_DAYS = 250
    ROLLING_BACK_DAYS = 10
    ROLLING_DATE_COL = 'date'
    SAVEING_DATE_COL = False
    def get_data(self , start , end):
        return index_weight_get_data(self , self.INDEX_CODE , start , end)

class CSI1000Weight(RollingFetcher):
    """CSI 1000 Weight"""
    START_DATE = 20041231
    DB_SRC = 'benchmark'
    DB_KEY = 'csi1000'
    INDEX_CODE = '000852.SH'
    ROLLING_SEP_DAYS = 250
    ROLLING_BACK_DAYS = 10
    ROLLING_DATE_COL = 'date'
    SAVEING_DATE_COL = False
    def get_data(self , start , end):
        return index_weight_get_data(self , self.INDEX_CODE , start , end , limit = 4000)
    
class CSI2000Weight(RollingFetcher):
    """CSI 2000 Weight"""
    START_DATE = 20131231
    DB_SRC = 'benchmark'
    DB_KEY = 'csi2000'
    INDEX_CODE = '932000.CSI'
    ROLLING_SEP_DAYS = 250
    ROLLING_BACK_DAYS = 10
    ROLLING_DATE_COL = 'date'
    SAVEING_DATE_COL = False
    def get_data(self , start , end):
        return index_weight_get_data(self , self.INDEX_CODE , start , end , limit = 4000)
