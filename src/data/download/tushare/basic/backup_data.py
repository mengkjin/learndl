"""
Tushare CSV backup data transformer.

Converts manually downloaded CSV backup files (adj_factor, daily, daily_basic,
moneyflow, stk_limit) into the same per-date database format used by the live
Tushare pipeline.

This is a fallback path for periods when the live Tushare API was unavailable.
Backup CSVs must be placed in ``PATH.backup/tushare/data/`` following the naming
convention ``{key}_{Base.Dates(date)}.csv``.
"""
from __future__ import annotations
import pandas as pd
import numpy as np

from src.proj import PATH , CALENDAR , DB , Base , Dates
from .core import TS

__all__ = ['TSBackUpDataTransform']

path_bak_data   = PATH.resource.joinpath('backup' , 'tushare' , 'data')
path_bak_record = PATH.resource.joinpath('backup' , 'tushare' , 'record')

class TSBackUpDataTransform(Base.BoundLogger):
    """
    Transformer that reads backup CSVs and writes them to the live database format.

    Required backup CSV keys: ``adj_factor``, ``daily``, ``daily_basic``,
    ``moneyflow``, ``stk_limit``.
    """
    REQUIRED_KEYS = ['adj_factor' , 'daily' , 'daily_basic' , 'moneyflow' , 'stk_limit']
    DB_KEYS = ['day' , 'day_val' , 'day_moneyflow' , 'day_limit']

    def get_bak_data(self , date : int , key : str):
        """get backup data from csv"""
        assert key in self.REQUIRED_KEYS , f'{key} is not in {self.REQUIRED_KEYS}'
        record_file = path_bak_data.joinpath(f'{key}_{Dates(date)}.csv')
        df = pd.read_csv(record_file)
        df.columns = df.columns.str.lower()
        return df

    def day(self , date : int):
        """transform daily quote data"""
        adj = self.get_bak_data(date , 'adj_factor').rename(columns={'adj_factor':'adjfactor'})

        quote = self.get_bak_data(date , 'daily').rename(columns={'pct_change':'pctchange','pre_close':'preclose','vol':'volume'})
        quote['volume'] = quote['volume'] / 10. # to 10^3
        quote['vwap'] = np.where(quote['volume'] == 0 , quote['close'] , quote['amount'] / quote['volume'])

        shr = self.get_bak_data(date , 'daily_basic').loc[:,['ts_code','trade_date' , 'total_share','float_share','free_share']]
        shr.loc[:,['total_share','float_share','free_share']] *= 1e4
        shr.loc[shr['free_share'].isna() , 'free_share'] = shr.loc[shr['free_share'].isna() , 'float_share']

        limit = self.get_bak_data(date , 'stk_limit')
        if len(limit) == 0:
            limit = quote.loc[:,['ts_code' , 'trade_date' , 'close']].copy()
            limit['up_limit'] = (limit['close'] * 1.1).round(2)
            limit['down_limit'] = (limit['close'] * 0.9).round(2)
            limit = limit.drop(columns=['close'])

        susp = pd.DataFrame(columns=pd.Index(['ts_code' , 'trade_date']))

        mutual_col = ['ts_code' , 'trade_date']
        trade = quote.merge(adj,on=mutual_col,how='left').\
            merge(limit,on=mutual_col,how='left').\
            merge(shr,on=mutual_col,how='left')
        trade['status'] = 1.0 * ~trade['ts_code'].isin(susp['ts_code']).fillna(0)
        trade['limit'] = 1.0 * (trade['close'] >= trade['up_limit']).fillna(0) - 1.0 * (trade['close'] <= trade['down_limit']).fillna(0)
        trade['turn_tt'] = (trade['volume'] / trade['total_share'] * 1e5).fillna(0)
        trade['turn_fl'] = (trade['volume'] / trade['float_share'] * 1e5).fillna(0)
        trade['turn_fr'] = (trade['volume'] / trade['free_share'] * 1e5).fillna(0)

        trade = TS.code_to_secid(trade).set_index('secid').sort_index().reset_index().loc[
            :,['secid', 'adjfactor', 'open', 'high', 'low', 'close', 'amount','volume', 'vwap', 
            'status', 'limit', 'pctchange', 'preclose', 'turn_tt','turn_fl', 'turn_fr']]
        return trade
    
    def day_val(self , date : int):
        """transform daily valuation data"""
        val = self.get_bak_data(date , 'daily_basic')
        val.loc[:,['total_share','float_share','free_share','total_mv','circ_mv']] *= 1e4
        val = TS.code_to_secid(val).set_index('secid').sort_index().reset_index().drop(columns='trade_date')
        return val
    
    def day_moneyflow(self , date : int):
        """transform daily moneyflow data"""
        mf = self.get_bak_data(date , 'moneyflow')
        mf = TS.code_to_secid(mf).set_index('secid').sort_index().reset_index().drop(columns='trade_date')
        return mf
    
    def day_limit(self , date : int):
        """transform daily limit data"""
        lmt = self.get_bak_data(date , 'stk_limit')
        lmt = TS.code_to_secid(lmt).set_index('secid').sort_index().reset_index().drop(columns='trade_date')
        return lmt
    
    def transform(self , date : int):
        """transform all data"""
        from src.data.util.prices.quality import quote_published

        db_src = 'trade'
        marker = self.path_record(date)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
        for db_key in self.DB_KEYS:
            data = getattr(self , db_key)(date)
            DB.save(data , db_src , db_key , date)
            if db_key == 'day':
                quote_published(date)

    def db_path(self , date : int , db_key : str):
        """get database path"""
        assert db_key in self.DB_KEYS , f'{db_key} is not in {self.DB_KEYS}'
        return DB.path('trade' , db_key , date)

    def db_path_backed(self , date : int , db_key : str):
        """get database path with backed suffix"""
        assert db_key in self.DB_KEYS , f'{db_key} is not in {self.DB_KEYS}'
        return DB.path('trade' , f'{db_key}.backed' , date)
    
    def db_path_backed_old(self , date : int , db_key : str):
        """get database path with backed old suffix"""
        assert db_key in self.DB_KEYS , f'{db_key} is not in {self.DB_KEYS}'
        path = self.db_path(date , db_key)
        return path.with_name(f'.{path.name}.bak')

    def clear_day(self , date : int):
        """clear all previous transformed backed data"""
        if self.path_record(date).exists():
            for db_key in self.DB_KEYS:
                path = self.db_path(date , db_key)
                backed_path = self.db_path_backed(date , db_key)
                backed_old_path = self.db_path_backed_old(date , db_key)
                if path.exists():
                    if not backed_path.exists():
                        backed_path.parent.mkdir(parents=True , exist_ok=True)
                        path.rename(backed_path)
                    else:
                        path.unlink()   
                backed_old_path.unlink(missing_ok=True)
            self.path_record(date).unlink(missing_ok=True)

    def clear_backed(self , date : int):
        """clear all backed data"""
        for db_key in self.DB_KEYS:
            backed_path = self.db_path_backed(date , db_key)
            backed_old_path = self.db_path_backed_old(date , db_key)
            backed_path.unlink(missing_ok=True)
            backed_old_path.unlink(missing_ok=True)

    def path_record(self , date : int):
        """get backed record path"""
        return path_bak_record.joinpath(f'{date}.backed')

    def get_baked_dates(self):
        """get all backed dates"""
        return [int(file.stem) for file in path_bak_record.glob('*.backed')]

    def get_bakable_dates(self):
        """get all bakable dates (has csv files)"""
        dates = CALENDAR.range(CALENDAR.td(CALENDAR.updated() , 1) , None , 'td' , updated = True)
        dates = [date for date in dates if self.bakable_date(date)]
        return dates
    
    def bakable_date(self , date : int):
        """check if a date is bakable (has all required csv files)"""
        paths = [path_bak_data.joinpath(f'{key}_{date}.csv') for key in self.REQUIRED_KEYS]
        return all([path.exists() for path in paths])
    
    @classmethod
    def update(cls):
        """update all bakable dates"""
        transformer = cls()
        for date in transformer.get_bakable_dates():
            transformer.transform(date)

    @classmethod
    def clear(cls , rollback_date : int | None = None):
        """clear all backed date data"""
        transformer = cls()
        if rollback_date:
            start = CALENDAR.td(rollback_date)
            dates = CALENDAR.range(start , None , type = 'td' , updated = True)
            dates = np.intersect1d(dates , transformer.get_baked_dates())
            dates = dates[dates > int(start)]
        else:
            dates = transformer.get_baked_dates()
        for date in dates:
            transformer.clear_day(date)
            if rollback_date:
                transformer.clear_backed(date)
