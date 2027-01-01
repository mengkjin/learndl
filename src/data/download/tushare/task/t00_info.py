"""Tushare fetchers for static reference data: stock list, calendar, industry, dividends."""
# do not use relative import in this file because it will be running in top-level directory
from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Any

from src.data.download.tushare.basic import InfoFetcher , TS
from src.data.util.industry import validate_industry_history
from src.proj import Base, DB, Dates

__all__ = ['Calendar' , 'Description' , 'SWIndustry' , 'ZXIndustry' , 'ChangeName']

class Calendar(InfoFetcher):
    """A share calendar"""
    DB_KEY = 'calendar'

    def get_data(self , date = None):
        renamer = {'cal_date' : 'calendar' ,
                   'is_open'  : 'trade'}
        fields : str | Any = list(renamer.keys()) if renamer else None
        
        df = self.locked_fetch(self.api.trade_cal , fields = fields , exchange='SSE')
        df = df.rename(columns=renamer).astype({'calendar':int}).sort_values('calendar').reset_index(drop = True)

        # process
        trd = df.query('trade == 1').reset_index(drop=True)
        trd['pre'] = trd['calendar'].shift(1, fill_value=-1)
        trd = df.merge(trd.drop(columns='trade') , on = 'calendar' , how = 'left').ffill().astype(int)
        trd['td_index'] = trd['trade'].cumsum()

        return trd
    
class Description(InfoFetcher):
    """A share description"""
    DB_KEY = 'description'

    def update_dates(self, dates: Base.intDates, **kwargs) -> Dates:
        """Drop pre-download membership even after a partially completed refresh."""
        from src.data.loader import DATAVENDOR

        try:
            return super().update_dates(dates, **kwargs)
        finally:
            DATAVENDOR.clear_listing_cache()

    def get_data(self , date = None):
        renamer = {
            'ts_code' : 'ts_code' ,
            'name':'sec_name' ,
            'exchange':	'exchange_name'	,
            'list_date' : 'list_dt' ,
            'delist_date' : 'delist_dt' ,
            'industry' : 'industry' ,
        }
        fields : str | Any = list(renamer.keys())
        dfs : list[pd.DataFrame] = []
        for list_status in ['L' , 'D' , 'P']:
            dfs.append(self.locked_fetch(self.api.stock_basic , fields = fields , list_status = list_status))
        df = pd.concat(dfs).rename(columns=renamer)
        df = TS.code_to_secid(df , drop_old=False).fillna({'list_dt':-1 , 'delist_dt':99991231}).astype({'list_dt':int , 'delist_dt':int}).reset_index(drop=True)
        return df
    
class SWIndustry(InfoFetcher):
    """A share sw industry"""
    DB_KEY = 'industry'

    def get_data(self, date=None):
        parts = []
        for flag in ('Y', 'N'):
            part = self.iterate_fetch(self.api.index_member_all, limit=2000, is_new=flag)
            if part.empty or 'is_new' not in part or not part.is_new.eq(flag).all():
                raise ValueError(f'Invalid SW industry response for is_new={flag}')
            parts.append(part)
        df = TS.code_to_secid(pd.concat(parts, ignore_index=True))
        df['in_date'] = df['in_date'].astype(int)
        df['out_date'] = df['out_date'].astype('Int64').fillna(99991231).astype(int)
        previous = None
        if DB.path(self.DB_SRC, self.DB_KEY).is_file():
            previous = DB.load(self.DB_SRC, self.DB_KEY, missing_ok=False)
        validate_industry_history(df, previous=previous)
        return df

    def update_dates(self, dates: Base.intDates, **kwargs) -> Dates:
        from src.data.util.stock_info import INFO

        updated = super().update_dates(dates, **kwargs)
        if len(updated):
            INFO.clear_all()
        return updated

class ZXIndustry(InfoFetcher):
    """A share zx industry"""
    DB_KEY = 'zx_industry' 
    def get_data(self , date = None):

        df1 = self.iterate_fetch(self.api.ci_index_member , limit = 2000 , is_new = 'Y')
        df2 = self.iterate_fetch(self.api.ci_index_member , limit = 2000 , is_new = 'N')

        df = pd.concat([df1 , df2])
        df = TS.code_to_secid(df).fillna({'in_date':99991231 , 'out_date':99991231}).astype({'in_date':int , 'out_date':int}).reset_index(drop=True)
        return df
    
class ChangeName(InfoFetcher):
    """A share change name table (for name change and get st/*st)"""
    DB_KEY = 'change_name'      
    def get_data(self , date = None):

        df = self.iterate_fetch(self.api.namechange , limit = 5000)
        df = TS.code_to_secid(df).fillna({'start_date':-1 , 'ann_date':-1 , 'end_date':99991231}).astype({'start_date':int , 'ann_date':int , 'end_date':int})
        df['entry_dt'] = np.where(df['ann_date'] > 0 , np.minimum(df['start_date'] , df['ann_date']) , df['ann_date'])
        df['remove_dt'] = df['end_date']
        assert df['change_reason'].isin(self.dangerous_type() + self.recover_type() + self.other_type()).all() , \
            f"Invalid change reason: {df['change_reason'][~df['change_reason'].isin(self.dangerous_type() + self.recover_type() + self.other_type())].unique()}"
        return df
    
    @staticmethod
    def dangerous_type():
        return [
            '终止上市', 'ST', '*ST', '暂停上市','撤消*ST并实行ST',
            '退市整理期','从ST变为*ST','叠加ST','叠加*ST','撤销叠加*ST', 'PT','高风险警示']

    @staticmethod
    def recover_type():
        return [
            '撤销ST', '撤销*ST', '摘星', '摘星改名', '恢复上市','撤销高风险警示','撤销PT'
        ]

    @staticmethod
    def other_type():
        return [
            '恢复上市加N', '其他'
        ]
