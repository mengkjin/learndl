"""
A downloader for sellside sql data
"""
from __future__ import annotations
import pandas as pd
import numpy as np
import sqlalchemy

from string import Template
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from sqlalchemy import create_engine , exc
from typing import Any , ClassVar , Literal , TypeAlias , overload

from src.proj import MACHINE , CALENDAR , Dates , DB , Base , Logger
from src.proj.util.functional.parallel import parallel
from src.data.util import secid_adjust , chinese_to_pinyin
from src.data.quality.valid_dates import (
    backfill_valid_values , cross_section_stats , load_valid_dates , upsert_valid_values ,
)

__all__ = ['SellsideSQLDownloader']

DownloadOption : TypeAlias = Literal['since' , 'dates']

factor_settings : dict[str,tuple[tuple[Any,...],dict[str,Any]]] = {
    'dongfang.hfq_chars' : (('dongfang' , 'hfq_chars'  , 'tradingdate' , 20050101 , 20251231 , '%Y%m%d') , {}) ,
    'dongfang.l2_chars'  : (('dongfang' , 'l2_chars'   , 'trade_date'  , 20130930 , 20251231 , '%Y%m%d') , {}) ,
    'dongfang.ms_chars'  : (('dongfang' , 'ms_chars'   , 'trade_date'  , 20050101 , 20251231 , '%Y%m%d') , {}) ,
    'dongfang.order_flow': (('dongfang' , 'order_flow' , 'trade_date'  , 20130930 , 20251231 , '%Y%m%d') , {}) ,
    'dongfang.gp'        : (('dongfang' , 'gp'         , 'tradingdate' , 20170101 , 20251231 , '%Y-%m-%d') , {}) ,
    'dongfang.tra'       : (('dongfang' , 'tra'        , 'tradingdate' , 20200101 , 20251231 , '%Y-%m-%d') , {}) ,
    'dongfang.hist'      : (('dongfang' , 'hist'       , 'tradingdate' , 20200101 , 20251231 , '%Y-%m-%d') , {}) ,
    'dongfang.scores_v0' : (('dongfang' , 'scores_v0'  , 'tradingdate' , 20171229 , 20251231 , '%Y-%m-%d') , {}) ,
    'dongfang.scores_v2' : (('dongfang' , 'scores_v2'  , 'tradingdate' , 20171229 , 20251231 , '%Y-%m-%d') , {}) ,
    'dongfang.scores_v3' : (('dongfang' , 'scores_v3' ,  'tradingdate' , 20171229 , 20251231 , '%Y-%m-%d') , {'connection_key' : 'dongfang2'}) ,
    'dongfang.factorvae' : (('dongfang' , 'factorvae'  , 'tradingdate' , 20200101 , 20251231 , '%Y-%m-%d') , {}) ,
    'huayuan.scores_v0'  : (('huayuan'  , 'scores_v0'  , 'trade_dt'    , 20260101 , 99991231 , '%Y-%m-%d') , {}) ,
    'huayuan.scores_v2'  : (('huayuan'  , 'scores_v2'  , 'trade_dt'    , 20260101 , 99991231 , '%Y-%m-%d') , {}) ,
    'huayuan.scores_v3'  : (('huayuan'  , 'scores_v3'  , 'trade_dt'    , 20260101 , 99991231 , '%Y-%m-%d') , {}) ,
    'huayuan.scores_v3_fast'   : (('huayuan' , 'scores_v3_fast'   , 'trade_dt' , 20171229 , 99991231 , '%Y-%m-%d') , {}) ,
    'huayuan.scores_v4_style'  : (('huayuan' , 'scores_v4_style'  , 'trade_dt' , 20171229 , 99991231 , '%Y-%m-%d') , {}) ,
    'huayuan.scores_v5' : (('huayuan' , 'pred_alpha'  , 'trade_dt' , 20171229 , 99991231 , '%Y-%m-%d') , {'local_name' : 'scores_v5'}) ,
    'huayuan.cmm'       : (('huayuan' , 'scores_v1'  , 'trade_dt' , 20171229 , 99991231 , '%Y-%m-%d') , {'local_name' : 'cmm'}) ,
    'huatai.dl_factors'        : (('huatai' , 'dl_factors'        , 'datetime' , 20170101 , 99991231 , '%Y-%m-%d') , {'sub_factors' : ['price_volume_nn','text_fadt_bert']}) ,
    'huatai.master_combined'   : (('huatai' , 'master_combined'   , 'datetime' , 20170101 , 99991231 , '%Y-%m-%d') , {}) ,
    'huatai.fundamental_value' : (('huatai' , 'fundamental_value' , 'datetime' , 20170101 , 99991231 , '%Y-%m-%d') , {}) ,
    # 'haitong.hf_factors' : (('haitong'  , 'hf_factors' , 'trade_dt'    , 20130101 , 99991231 , '%Y%m%d') , {}) ,
    # 'haitong.dl_factors' : (('haitong'  , 'dl_factors' , 'trade_dt'    , 20161230 , 99991231 , '%Y%m%d') , {}) ,
    # 'guosheng.gs_pv_set1': (('guosheng' , 'gs_pv_set1' , 'date'        , 20100129 , 99991231 , '%Y%m%d') , {}) ,
    # 'kaiyuan.positive'   : (('kaiyuan' , 'positive' , 'date' , 20140130 , None , '%Y%m%d') , 
    #                         {'sub_factors' : ['active_trading','apm','opt_synergy_effect','large_trader_ret_error','offense_defense','high_freq_shareholder','pe_change']}) ,
    # 'kaiyuan.negative'   : (('kaiyuan' , 'negative' , 'date' , 20140130 , None , '%Y%m%d') , 
    #                         {'sub_factors' : ['smart_money','ideal_vol','ideal_reverse','herd_effect','small_trader_ret_error']}) ,
}

MAX_MAX_WORKERS: int = 3
@dataclass
class Connection:
    """a connection to a sellside sql database"""
    dialect     : str
    username    : str
    password    : str
    host        : str
    port        : int | str
    database    : str 
    driver      : str | None = None
    stay_connect: bool = True

    mysql_timeout_connect : ClassVar[float] = 10.
    mysql_timeout_read  : ClassVar[float] = 300.
    max_connections : ClassVar[int] = 3
    stored_connections : ClassVar[dict[str,Connection]] = {}

    @property
    def engine(self) -> sqlalchemy.engine.base.Engine:
        """Return a process-wide singleton Engine per Connection instance.

        Previously each call created a new Engine; ``reconnect()`` then left
        orphaned pools holding live MySQL sessions until GC, exhausting
        ``max_user_connections`` (often 5) for the DB user.
        """
        if hasattr(self , '_engine'):
            return self._engine
        engine_kwargs = {
            'pool_pre_ping' : True ,
            'pool_recycle' : 1800 ,
            'pool_size' : self.max_connections ,
            'max_overflow' : 1 ,
        }
        if self.dialect.startswith('mysql'):
            engine_kwargs['connect_args'] = {'connect_timeout' : self.mysql_timeout_connect , 'read_timeout' : self.mysql_timeout_read}
        self._engine = create_engine(self.url , **engine_kwargs)
        return self._engine

    def reconnect(self) -> Connection:
        _ = self.close().engine
        return self

    def get_connection(self) -> sqlalchemy.engine.base.Connection:
        return self.engine.connect()

    @property
    def url(self) -> str:
        connect_url = Template('${dialect}://${username}:${password}@${host}:${port}/${database}').substitute(
            dialect  = self.dialect,
            username = self.username,
            password = self.password,
            host     = self.host,
            port     = self.port,
            database = self.database,
        )
        if self.driver : 
            connect_url += f'?driver={self.driver}'
        return connect_url
    
    def close(self) -> Connection:
        if hasattr(self , '_engine'):
            self._engine.dispose()
            delattr(self , '_engine')
        return self

    @classmethod
    def connection(cls , key : str) -> Connection:
        if key not in cls.stored_connections:
            kwargs : dict[str,Any] = {**MACHINE.secret.get('accounts' , f'sellside/{key}')}
            type : str = kwargs.pop('type')
            assert type.startswith('sql') , f'{key} is not a valid sql source'
            if type.endswith('.disabled'):
                Logger.alert1(f'{key} is disabled' , indent = 1 , vb_level = 2)
            
            for system in ['linux' , 'windows' , 'macos']:
                driver : str | None = kwargs.pop(f'driver.{system}' , None)
                if driver and system == MACHINE.system_name:
                    kwargs['driver'] = driver
            cls.stored_connections[key] = Connection(**kwargs)
        return cls.stored_connections[key]

    @classmethod
    def available_keys(cls) -> list[str]:
        return [key for key , value in MACHINE.secret.get('accounts' , 'sellside').items() if value['type'] == 'sql']

    @classmethod
    def test_all_connections(cls) -> None:
        for key in cls.available_keys():
            try:
                connection = cls.connection(key)
                connection.get_connection
                connection.close()
                Logger.success(f'{key} connection test passed' , indent = 1 , vb_level = 2)
            except Exception as e:
                Logger.error(f'{key} connection test failed: {e}' , indent = 1 , vb_level = 2)
                Logger.print_exc(e)

class SellsideSQLDownloader(Base.BasicUpdater):
    """a downloader for sellside sql data"""
    DB_SRC : str = 'sellside'
    MAX_WORKERS: int = min(1 , MAX_MAX_WORKERS)
    ACCEPTABLE_UPDATE_TYPES = (Base.UpdateType.UPDATE , )

    def __init__(
        self , factor_src : str , factor_set : str , date_col : str , 
        start_date : int , end_date : int = 99991231 , date_fmt : str | None = None , 
        sub_factors : list | None = None , connection_key : str = '' , * , 
        local_name : str | None = None ,
        indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1 , **kwargs
    ):
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.factor_src = factor_src
        self.factor_set = factor_set
        # Keep the remote SQL table separate from the local key/value column.
        self.local_name = local_name or factor_set
        self.date_col = date_col
        self.start_date = start_date
        self.end_date = end_date
        self.date_fmt = date_fmt
        self.sub_factors = sub_factors
        self.connection_key = connection_key
        
        assert 19000101 <= self.start_date <= self.end_date <= 99991231 , \
            f'start_date {self.start_date} must be greater than 19000101 and less than end_date {self.end_date} and less than 99991231'
        
    @classmethod
    def parse_update_input(cls , *args , **kwargs) -> dict[str , Any]:
        return super().parse_update_input(*args , key='sellside_sql' , **kwargs)
        
    @classmethod
    def proceed_update(
        cls , * , indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1 ,
        keys = None , **kwargs
    ) -> Base.UpdateFlag:
        for downloader in cls.factors_downloaders(keys).values():
            downloader.ensure_valid_values()
        status = cls.update_since(trace = 0 , keys = keys)
        cls._warn_delayed(CALENDAR.update_to(key='sellside_sql'), keys)
        return status

    @classmethod
    def _warn_delayed(cls, date: int, keys=None) -> None:
        """Summarize active feeds once, without changing the age limit on alpha reads."""
        delayed: list[str] = []
        for key, downloader in cls.factors_downloaders(keys).items():
            if not downloader.start_date <= date <= downloader.end_date:
                continue
            try:
                valid = load_valid_dates(downloader.db_key)
                available = valid[valid <= date] if valid is not None else None
                if available is None or not len(available):
                    delayed.append(f'{key} (no valid date)')
                    continue
                latest = int(available.max())
                lag = CALENDAR.diff_days(latest, date, 'td')
                if lag > 3:
                    delayed.append(f'{key} ({latest}, {lag} trading days)')
            except Exception as exc:
                delayed.append(f'{key} (freshness unavailable, {type(exc).__name__})')
        if delayed:
            Logger.conclude(f'Sellside freshness at {date}: {", ".join(delayed)}', level='warning')

    def __repr__(self):
        return f'{self.__class__.__name__}(factor_src={self.factor_src},factor_set={self.factor_set})'

    @property
    def db_key(self) -> str:
        return f'{self.factor_src}.{self.local_name}'

    @property
    def use_connection_key(self) -> str:
        return self.connection_key if self.connection_key else self.factor_src

    @cached_property
    def connection(self) -> Connection:
        return Connection.connection(self.use_connection_key)

    def sqlline_start_dt(self) -> str:
        if self.factor_src == 'haitong':
            if self.factor_set == 'hf_factors':
                template = Template('select min(${date_col}) from daily_factor_db.dbo.JSJJHFFactors')
            else:
                template = Template('select min(${date_col}) from daily_factor_db.dbo.JSJJHFFactors2')
        elif self.factor_src == 'huatai':
            if self.factor_set == 'dl_factors':
                template = Template('select min(${date_col}) from price_volume_nn')
            else:
                template = Template('select min(${date_col}) from ${factor_set}')
        elif self.factor_src == 'kaiyuan':
            template = Template('select min(${date_col}) from public.smart_money')
        elif self.factor_src in ['dongfang' , 'huayuan' , 'guosheng' , 'guojin']:
            template = Template('select min(${date_col}) from ${factor_set}')
        else:
            raise ValueError(f'Undefined startdt query for factor source: {self.factor_src}')
        sqlline = template.substitute(date_col = self.date_col , factor_set = self.factor_set)
        return sqlline

    def sqlline_factor_values(self , start : int | str , end : int | str , sub_factor : str | None = None) -> str:
        if self.factor_src == 'haitong':
            if self.factor_set == 'hf_factors':
                template = Template('select * from daily_factor_db.dbo.JSJJHFFactors t where t.${date_col} between \'${start}\' and \'${end}\'')
            else:
                template = Template('select s_info_windcode , trade_dt , f_value , model from daily_factor_db.dbo.JSJJHFFactors2 t where t.${date_col} between \'${start}\' and \'${end}\'')
        elif self.factor_src == 'huatai':
            if self.factor_set == 'dl_factors':
                template = Template('select * from ${sub_factor} where ${date_col} >= \'${start}\' and ${date_col} <= \'${end}\'')
            else:
                template = Template('select * from ${factor_set} where ${date_col} >= \'${start}\' and ${date_col} <= \'${end}\'')
        elif self.factor_src == 'kaiyuan':
            template = Template('select * from public.${sub_factor} where ${date_col} >= \'${start}\' and ${date_col} <= \'${end}\'')
        elif self.factor_src in ['dongfang' , 'huayuan' , 'guosheng' , 'guojin']:
            template = Template('select * from ${factor_set} where ${date_col} between \'${start}\' and \'${end}\'')
        else:
            raise ValueError(f'Undefined factor values query for factor source: {self.factor_src}')
        sqlline = template.substitute(date_col = self.date_col , factor_set = self.factor_set , start = start , end = end , sub_factor = sub_factor)
        return sqlline

    def get_connection(self) -> Connection:
        return Connection.connection(self.use_connection_key)
    
    def download(
        self , option : DownloadOption , overwrite : bool = False ,
        dates : Base.alias.DateType = None , trace = 1 , 
    ) -> Base.UpdateFlag:
        stored_dates = DB.dates(self.DB_SRC , self.db_key)
        if option == 'since':
            if overwrite:
                raise ValueError('overwrite is only supported for sellside sql download option "dates"')
            if trace > 0 and len(stored_dates) > trace: 
                stored_dates = stored_dates[:-trace]
            if len(stored_dates): 
                start = max(self.start_date , CALENDAR.td(stored_dates[-1],1).td)
            else:
                start = self.start_date
            # Clamp by factor-level end_date (e.g. discontinued dongfang.scores_v* at 20251231)
            start , end = CALENDAR.update_schedule(start , self.end_date , key = 'sellside_sql')
            dates = Dates(start , end)
        else:
            ranged = Dates(dates , self.start_date , self.end_date)
            dates = ranged if overwrite else ranged.diff(stored_dates)
        segments = dates.segments(60 , require_consecutive = 'td')

        if not segments: 
           return Base.UpdateFlag.SKIPPED
        self.logger.stdout(f'Download: {self.DB_SRC}/{self.db_key} at {dates}, total {len(segments)} periods' , idt = 1 , vb = 2)

        method = 'forloop' if self.MAX_WORKERS == 1 or self.factor_src == 'dongfang' else 'thread'
        calls = [(self.download_segment, (segment ,)) for segment in segments]
        results = parallel(calls, method = method, max_workers = self.MAX_WORKERS)
        if any(not result for result in results.values()):
            return Base.UpdateFlag.FAILED
        return Base.UpdateFlag.SUCCESS

    def download_segment(self , segment : Dates) -> bool:
        if segment.empty:
            return True
        with self.logger.subprocess(idt = 1):
            t0 = datetime.now()
            try:
                df = self.query_factor_values(segment.min , segment.max)
            except Exception as e:
                self.logger.error(f'Error in download_segment of {self.DB_SRC}/{self.db_key} at {segment}: {e}')
                self.logger.print_exc(e)
                return False
            num_dates = self.save_data(df)
            if num_dates > 0:
                self.logger.success(
                    f'Download {self.DB_SRC}/{self.db_key} at {segment}, total {num_dates} dates,' 
                    f'time cost {Base.Since(t0)}')
            else:
                self.logger.skipping(f'No data for {self.DB_SRC}/{self.db_key} at {segment}')
            return True

    @overload
    def download_period(self , dates : Dates , /) -> bool:
        """download the data for a given dates"""
    @overload
    def download_period(self , start : int , end : int , /) -> bool:
        """download the data for a given start and end date"""
    def download_period(self , start : int | Dates , end : int | None = None) -> bool:
        with self.logger.subprocess(idt = 1):
            t0 = datetime.now()
            try:
                if isinstance(start , Dates):
                    assert end is None , 'end must be None when dates is a Dates object'
                    dates = start
                else:
                    assert end is not None , 'end must be provided when start is not a Dates object'
                    dates = Dates(start , end)
                df = self.query_factor_values(dates.min , dates.max)
            except Exception as e:
                self.logger.error(f'Error in download_period of {self.DB_SRC}/{self.db_key} at {dates}: {e}')
                self.logger.print_exc(e)
                return False
            num_dates = self.save_data(df)
            if num_dates > 0:
                self.logger.success(
                    f'Download {self.DB_SRC}/{self.db_key} at {dates}, '
                    f'total {num_dates} dates, time cost {Base.Since(t0)}'
                )
            else:
                self.logger.skipping(f'No data for {self.DB_SRC}/{self.db_key} at {dates}')
            return True

    def query_start_dt(self):
        conn = self.connection.get_connection()
        try:
            return pd.read_sql_query(self.sqlline_start_dt() , conn)
        finally:
            conn.close()
    
    def query_factor_values(self , start : int = 20230101 , end : int = 20230131 ,  attempts : int = 2):
        start_str = CALENDAR.reformat(start , old_fmt = '%Y%m%d' , new_fmt = self.date_fmt)
        end_str   = CALENDAR.reformat(end   , old_fmt = '%Y%m%d' , new_fmt = self.date_fmt)
        
        df_input = None
        conn = None
        i = 0
        while i <= attempts:
            try:
                conn = self.connection.get_connection()
                if self.sub_factors is None:
                    df_input = pd.read_sql_query(self.sqlline_factor_values(start_str , end_str) , conn)
                else:
                    df_input = {sub_factor:pd.read_sql_query(self.sqlline_factor_values(start_str , end_str , sub_factor) , conn) for sub_factor in self.sub_factors}
                break
            except (exc.ResourceClosedError , exc.OperationalError) as e:
                self.logger.alert1(f'{self.factor_src} Connection is encountered an error ({e!s}), re-connect')
                self.connection.reconnect()
            finally:
                if conn is not None:
                    conn.close()
            i += 1
        df = self.df_process(df_input)
        return df

    def df_process(self , df_input : pd.DataFrame | dict[Any, pd.DataFrame] | None):
        if df_input is None: 
            return None
        elif isinstance(df_input , pd.DataFrame):
            df = df_input
            df.columns = [col.lower() for col in df.columns]
        elif isinstance(df_input , dict):
            dfs = df_input
            for k,v in dfs.items():
                v.columns = [col.lower() for col in v.columns]

        if self.factor_src == 'haitong':
            assert isinstance(df_input , pd.DataFrame) , f'haitong {type(df_input)} is not a pd.DataFrame'
            df = secid_adjust(df , 's_info_windcode' , decode_first=True)
            if self.factor_set == 'hf_factors':
                df = df.reset_index(drop = True)
            else:
                df.loc[:,'model'] = 'haitong_dl_' + df.loc[:,'model'].astype(str)
                df = df.pivot_table('f_value',['date','secid'],'model').reset_index()
        elif self.factor_src == 'dongfang':
            assert isinstance(df_input , pd.DataFrame) , f'dongfang {type(df_input)} is not a pd.DataFrame'
        elif self.factor_src == 'huayuan':
            assert isinstance(df_input , pd.DataFrame) , f'huayuan {type(df_input)} is not a pd.DataFrame'
            df = df.rename(columns = {'factor_value':self.local_name})
            
        elif self.factor_src == 'kaiyuan':
            assert isinstance(df_input , dict) , f'kaiyuan {type(df_input)} is not a dict'
            df = pd.DataFrame(columns = pd.Index([self.date_col,'code'])).astype(int)
            for k,subdf in dfs.items():
                df = df.merge(subdf.rename(columns = {'factor':k}),how='outer',on=[self.date_col,'code'])
        elif self.factor_src == 'huatai' and self.factor_set == 'dl_factors':
            assert isinstance(df_input , dict) , f'huatai {type(df_input)} is not a dict'
            df = pd.DataFrame(columns = pd.Index([self.date_col,'instrument'])).astype(int)
            for k , subdf in dfs.items():
                assert self.date_col in subdf.columns , subdf.columns
                df = df.merge(subdf.rename(columns = {'value':k}),how='outer',on=[self.date_col,'instrument'])

        elif self.factor_src == 'huatai':
            assert isinstance(df_input , pd.DataFrame) , f'huatai {type(df_input)} is not a pd.DataFrame'
            df = df.rename(columns = {'value':self.factor_set})

        elif self.factor_src == 'guojin':
            ...
        elif self.factor_src == 'guosheng':
            assert isinstance(df_input , pd.DataFrame) , f'guosheng {type(df_input)} is not a pd.DataFrame'
            df.columns = [chinese_to_pinyin(col) for col in df.columns]
            
        df = secid_adjust(df , drop_old=True)
        df = df.rename(columns = {self.date_col.lower():'date'})
        df['date'] = df['date'].astype(str).str.replace('[-.a-zA-Z]','',regex=True).astype(int)

        int_columns = df.columns.to_numpy(str)[df.columns.isin(['date', 'secid'])]
        flt_columns = df.columns.difference(int_columns.tolist())  
        df = df.astype({col:int for col in int_columns} | {col:float for col in flt_columns}).fillna(np.nan)
        return df

    def save_data(self , data : pd.DataFrame | None) -> int:
        if data is None or data.empty or len(data) == 0: 
            return 0
        if not pd.api.types.is_integer_dtype(data['date']) or data['date'].isna().any():
            raise ValueError(f'Expected non-null integer partition dates for {self.db_key}')
        data = data.sort_values(['date', 'secid'], ignore_index=True)
        status = 0
        rows : list[dict[str , int | bool]] = []
        for _, group in data.groupby('date', sort=False):
            data_at_d = group.reset_index(drop=True)
            date = data_at_d['date'].iat[0]
            if not isinstance(date, (int, np.integer)):
                raise ValueError(f'Expected an integer partition date for {self.db_key}, got {date!r}')
            day = int(date)
            # Keep the file even when the cross-section is all-null so date diffs
            # treat the vendor day as already stored. Stats still record the day.
            stats = cross_section_stats(data_at_d , day)
            DB.save(data_at_d , self.DB_SRC , self.db_key , day , indent = self.indent + 1 , vb_level = self.vb_level + 1)
            rows.append(stats)
            if not stats['is_valid']:
                self.logger.alert1(
                    f'{self.db_key} at {day} has no finite factor values; '
                    'file kept and marked is_valid=False'
                )
            status += 1
        if rows:
            upsert_valid_values(self.db_key , pd.DataFrame(rows) , self.DB_SRC)
        return status

    def ensure_valid_values(self) -> int:
        """Backfill stats when the file is missing or stored dates are absent from it."""
        filled = backfill_valid_values(self.db_key , self.DB_SRC , full = False)
        if filled:
            self.logger.stdout(f'{self.db_key} valid_values filled {filled} stored dates')
        return filled

    @classmethod
    def default_factors(cls , keys : Base.alias.NamesType = None) -> dict[str,SellsideSQLDownloader]:
        downloaders : dict[str,SellsideSQLDownloader] = {}
        for k in Base.ensure_name_list(keys , cls.available_factors()):
            args , kwargs = factor_settings[k]
            downloaders[k] = cls(*args , **kwargs)
        return downloaders

    @classmethod
    def available_factors(cls) -> list[str]:
        return list(factor_settings.keys())

    @classmethod
    def test_all_factors(cls) -> None:
        for key , downloader in cls.factors_downloaders().items():
            try:
                downloader.query_start_dt()
                downloader.logger.success(f'{downloader.factor_src}.{downloader.factor_set} start dt query passed')
            except Exception as e:
                downloader.logger.error(f'{downloader.factor_src}.{downloader.factor_set} start dt query failed: {e}')

    @classmethod
    def factors_downloaders(cls , keys = None) -> dict[str,SellsideSQLDownloader]:
        return cls.default_factors(keys)
        
    @classmethod
    def update_since(cls , trace = 0 , keys = None) -> Base.UpdateFlag:
        flags = Base.UpdateFlagList()
        for key , downloader in cls.factors_downloaders(keys).items():  
            flags += downloader.download('since' , trace = trace)
        return flags.summarize()

    @classmethod
    def update_dates(cls , start : int , end : int , overwrite : bool = False , keys = None) -> Base.UpdateFlag:
        start , end = CALENDAR.update_schedule(start , end , key='sellside_sql')
        dates = Dates(start , end)
        if dates.empty: 
            return Base.UpdateFlag.SKIPPED

        flags = Base.UpdateFlagList()
        for key , downloader in cls.factors_downloaders(keys).items():  
            flags += downloader.download('dates' , dates=dates , overwrite = overwrite)
        return flags.summarize()
        
if __name__ == '__main__':
    from src.data.download.sellside.from_sql import SellsideSQLDownloader

    start , end = CALENDAR.update_schedule(20100901 , 20100915 , key = 'sellside_sql')
    dates = Dates(start , end)

    downloader = SellsideSQLDownloader.factors_downloaders('dongfang.hfq_chars')['dongfang.hfq_chars']
    df = downloader.query_factor_values(start , end)
