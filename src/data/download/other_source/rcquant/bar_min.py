"""
RiceQuant (rqdatac) minute-bar downloader.

Downloads 1-minute OHLCV bars for equities (CS), ETFs, futures, and convertible
bonds via the ``rqdatac`` Python API.

Daily update swallows quota exhaustion (warning only) so later pipeline steps
keep running. Historical sec backfill (``backfill_sec_min``) stops immediately
on quota so leftover quota is not wasted.

Start date behaviour (daily update):
- Equity bars: enabled from 2024-11-01 on non-HFM machines; disabled on HFM machines.
- ETF/future/CB bars: enabled from 2023-06-01 on updatable machines; disabled elsewhere.

Historical sec backfill (``backfill_sec_min``) walks from the day before 20241101
back to 20070101, independent of ``src_start_date``. Stops before saving a day
with fewer than five stocks with valid prices on either SH or SZ. Historical
backfill is manual only; daily update does not trigger it.
"""
from __future__ import annotations
import rqdatac
import pandas as pd
import polars as pl
import numpy as np
import warnings

from datetime import datetime
import os
from typing import Any , Literal , TypeAlias
from collections.abc import Sequence

from src.proj import MACHINE , CALENDAR , Dates , DB , Base , Save , Load , Logger
from src.proj.db.io.table_schema import normalize_frame
from src.proj.util.catcher import IOCatcher
from src.data.util import secid_adjust , trade_min_reform_pl

from .initializer import RQInitializer , MinDataType , RQ_PATH , QuotaExceeded , is_quota_exceeded

from .storage import BAR_IPC, RAW_IPC, locked_day, date_lock, atomic_frame, sample_size

__all__ = ['KNOWN_NATIVE_GAPS', 'RcquantMinBarDownloader']

RcquantFileType : TypeAlias = Literal['secdf' , 'min']
SEC_BACKFILL_FLOOR = 20070101
SEC_BACKFILL_MAX_DAYS_DEFAULT = 5
SEC_BACKFILL_MIN_STOCKS = 5
SEC_NONE_START = 20261125
SEC_PERIODS = (1, 5, 10, 15, 30, 60)
ADJUST_COLUMN = '_adjust_type'
# Missing native stock-minute observations in the historical provider universe.
KNOWN_NATIVE_GAPS = {20081024: ['601607.XSHG'], 20081027: ['601607.XSHG']}


class SecBackfillQualityError(ValueError):
    """Insufficient equity coverage to continue backfilling older dates."""


def check_sec_backfill_quality(
    data : pd.DataFrame | None , instrument_list : pd.DataFrame , date : int ,
) -> None:
    """Count distinct listed stocks with at least one finite, positive close per market.

    Match against the day's CS instrument list, not code prefixes (which can also
    identify indices/funds). Accept both provider and locally cached code suffixes.
    Zero volume is allowed; all-null/invalid price placeholders do not count.
    """
    def normalize(codes : pd.Series) -> pd.Series:
        return codes.astype(str).str.replace('.XSHG', '.SH', regex=False).str.replace('.XSHE', '.SZ', regex=False)

    counts = {'SH': 0, 'SZ': 0}
    if isinstance(data, pd.DataFrame) and not data.empty and {'code', 'close'}.issubset(data.columns):
        close = pd.to_numeric(data['close'], errors='coerce')
        codes = normalize(data.loc[np.isfinite(close) & (close > 0), 'code'])
        stocks = normalize(instrument_list['code'])
        codes = codes[codes.isin(stocks)].drop_duplicates()
        counts = {market: int(codes.str.endswith(f'.{market}').sum()) for market in counts}
    if any(count < SEC_BACKFILL_MIN_STOCKS for count in counts.values()):
        raise SecBackfillQualityError(
            f'{date}: SH={counts["SH"]}, SZ={counts["SZ"]}; '
            f'each exchange requires at least {SEC_BACKFILL_MIN_STOCKS} stocks with valid minute prices'
        )

def src_start_date(data_type : MinDataType) -> int:
    never = 20401231
    if data_type == 'sec':
        return never if MACHINE.belong_to_hfm else 20241101
    elif not MACHINE.updatable:
        return never
    else:
        assert data_type in ['etf' , 'fut' , 'cb'] , f'unsupported data type: {data_type}'
        return 20230601

def src_key(data_type : MinDataType , x_min : int = 1) -> str:
    if data_type == 'sec':
        prefix = ''
    else:
        prefix = f'{data_type}_'
    if x_min == 1:
        return f'{prefix}min'
    else:
        return f'{prefix}{x_min}min'

def load_list(date : int , data_type : MinDataType) -> pd.DataFrame | None:
    path = RQ_PATH.joinpath(f'{data_type}list').joinpath(f'{date}.feather')
    if path.exists(): 
        return Load.df(path)
    return None

def write_list(df : pd.DataFrame , date : int , data_type : MinDataType , *, atomic: bool = False) -> None:
    path = RQ_PATH.joinpath(f'{data_type}list').joinpath(f'{date}.feather')
    prefix = f'RcQuant {data_type} list {date}'
    if atomic:
        atomic_frame(df, path, vb_level='max', prefix=prefix)
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        Save.df(df, path, vb_level='max', prefix=prefix)

def raw_min_path(date: int, data_type: MinDataType):
    root = RQ_PATH if sample_size.get() <= 0 else RQ_PATH / '.samples' / str(sample_size.get())
    return root / f'{data_type}min' / f'{date}.feather'

def load_min(date : int , data_type : MinDataType) -> pd.DataFrame | None:
    path = raw_min_path(date, data_type)
    if path.exists(): 
        return Load.df(path)
    return None

def write_min(df : pd.DataFrame , date : int , data_type : MinDataType) -> None:
    path = raw_min_path(date, data_type)
    path.parent.mkdir(exist_ok=True , parents=True)
    atomic_frame(df, path, ipc_compression=RAW_IPC if data_type == MinDataType.SEC else None,
                 vb_level='max', prefix=f'RcQuant {data_type} min {date}')

def is_none_min(frame: pd.DataFrame | None) -> bool:
    return frame is not None and not frame.empty and ADJUST_COLUMN in frame and bool(
        frame[ADJUST_COLUMN].eq('none').all()
    )

def _sec_receipt(date: int):
    return raw_min_path(date, MinDataType.SEC).parent / '.none_published' / f'{date}.feather'

def minute_identity(path) -> dict:
    info = path.stat()
    return {'size': info.st_size, 'mtime_ns': info.st_mtime_ns, 'inode': info.st_ino}

def _raw_identity(date: int) -> dict:
    return minute_identity(raw_min_path(date, MinDataType.SEC))

def sec_none_published(date: int) -> bool:
    receipt = _sec_receipt(date)
    raw = raw_min_path(date, MinDataType.SEC)
    return (receipt.is_file() and raw.is_file()
            and pd.read_feather(receipt).to_dict('records') == [_raw_identity(date)]
            and not x_mins_to_update(date, MinDataType.SEC)
            and DB.path('trade', 'min', date).is_file())

def _save_bar(df, db_src, db_key, date=None, **kwargs):
    from src.proj.db.interface.db_path import DBPath
    descriptor = DBPath(db_src, db_key)
    path = descriptor.path_exact(date)
    if sample_size.get() > 0:
        path = RQ_PATH / '.samples' / str(sample_size.get()) / db_key / f'{date}{path.suffix}'
    stock_keys = {src_key(MinDataType.SEC, period) for period in SEC_PERIODS}
    compression = BAR_IPC if db_src == 'trade' and db_key in stock_keys else None
    result = atomic_frame(df, path, ipc_compression=compression, **kwargs)
    if sample_size.get() <= 0:
        descriptor.clear_date_cache()
    return result


def rcquant_past_dates(data_type : MinDataType , file_type : RcquantFileType) -> Dates:
    path = RQ_PATH.joinpath(f'{data_type}min') if file_type == 'min' else RQ_PATH.joinpath(f'{data_type}df')
    past_files = [p for p in path.iterdir() if not p.name.startswith('.') and p.suffix == '.feather']
    past_dates = sorted([int(p.name.split('.')[-2][-8:]) for p in past_files])
    return Dates(past_dates)
    
def stored_dates(data_type : MinDataType , x_min : int = 1) -> Dates:
    assert x_min in [1 , 5 , 10 , 15 , 30 , 60] , f'only support 1min , 5min , 10min , 15min , 30min , 60min : {x_min}'
    if x_min != 1:
        assert data_type == 'sec' , f'only sec support {x_min}min : {data_type}'
    return DB.dates('trade' , src_key(data_type , x_min) , use_alt = False)

def last_date(data_type : MinDataType , offset : int = 0 , x_min : int = 1) -> int:
    dates = stored_dates(data_type , x_min)
    last_dt = max(dates) if len(dates) > 0 else 19970101
    return CALENDAR.cd(last_dt , offset)

def target_dates(
    data_type : MinDataType , start : int , end : int | None = None , * , overwrite : bool = False
) -> Dates:
    start = max(start , src_start_date(data_type))
    start , end = CALENDAR.update_schedule(start , end , key = 'rcquant_min')
    dates = Dates(start , end)
    if not overwrite:
        stored = stored_dates(data_type, 1)
        dates = dates.diff(stored)
        if data_type == MinDataType.SEC and end >= SEC_NONE_START:
            dates += Dates([int(dt) for dt in stored.slice(max(start, SEC_NONE_START), end)
                            if not sec_none_published(int(dt))])
    return dates

def x_mins_target_dates(
    data_type : MinDataType , start : int , end : int | None = None , * , overwrite : bool = False
) -> Dates:
    dates = Dates()
    if data_type != 'sec': 
        return dates
    end = CALENDAR.update_to(key = 'rcquant_min') if end is None else end
    for x_min in [5 , 10 , 15 , 30 , 60]:
        source_dates = DB.dates('trade' , src_key(data_type , 1))
        stored = DB.dates('trade' , src_key(data_type , x_min))
        sliced = source_dates.slice(min(start , src_start_date(data_type)) , end)
        target = sliced if overwrite else sliced.diff(stored)
        dates += target
    return dates

def x_mins_to_update(date : int , data_type : MinDataType) -> list[int]:
    if data_type != 'sec': 
        return []
    x_mins : list[int]= []
    for x_min in [5 , 10 , 15 , 30 , 60]:
        path = DB.path('trade' , src_key(data_type , x_min) , date)
        if not path.exists(): 
            x_mins.append(x_min)
    return x_mins

def backfill_sec_dates() -> Dates:
    """Trading days in [20070101, last td before daily src_start) missing from trade/min."""
    ceiling = src_start_date(MinDataType.SEC)
    if ceiling >= 20400101:
        return Dates()
    upper = int(CALENDAR.td(ceiling , -1))
    if SEC_BACKFILL_FLOOR > upper:
        return Dates()
    return Dates(SEC_BACKFILL_FLOOR , upper).diff(stored_dates(MinDataType.SEC , 1))

def _as_yyyymmdd(complete_time : Any) -> int | None:
    if complete_time is None:
        return None
    if isinstance(complete_time , datetime):
        return int(complete_time.strftime('%Y%m%d'))
    digits = str(complete_time).strip()[:10].replace('-' , '')
    if len(digits) >= 8 and digits[:8].isdigit():
        return int(digits[:8])
    return None

def daily_update_succeeded_today() -> bool:
    """True if autorun daily_update marked success with complete_time on calendar today (BJ)."""
    from src.proj.util.script.task_record import TaskRecorder
    recorder = TaskRecorder('autorun' , 'daily_update')
    today = CALENDAR.today()
    for row in recorder.get_finished_tasks():
        success , complete_time = row[1] , row[2]
        if not success:
            continue
        if _as_yyyymmdd(complete_time) == today:
            return True
    return False

def _backfill_deadline_hit(started_at : datetime) -> bool:
    """Stop starting new dates after midnight, or in the last minute of the 23:xx window."""
    now = CALENDAR.now(bj_tz = True)
    if now.date() > started_at.date():
        return True
    return now.hour == 23 and now.minute >= 59

def _handle_quota(text : str | BaseException , * , raise_on_quota : bool) -> None:
    """Always log quota so HTML/email see it; raise only on the backfill path."""
    Logger.warning(f'RcQuant quota exceeded: {text}')
    if raise_on_quota:
        raise QuotaExceeded(str(text))

def rq_call(method, *args, raise_on_quota: bool = False, **kwargs) -> Any:
    """Detect quota failures reported as exceptions, warnings or provider output."""
    catcher = IOCatcher()
    catcher.keep_original = True
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter('always')
        try:
            with catcher:
                data = method(*args, **kwargs)
        except QuotaExceeded as e:
            _handle_quota(e , raise_on_quota = raise_on_quota)
            return None
        except Exception as e:
            if is_quota_exceeded(e):
                _handle_quota(e , raise_on_quota = raise_on_quota)
                return None
            raise
    blob = '\n'.join(filter(None , (
        catcher.contents['stdout'] ,
        catcher.contents['stderr'] ,
        *(str(w.message) for w in caught) ,
    )))
    if raise_on_quota and is_quota_exceeded(blob):
        _handle_quota(blob, raise_on_quota=True)
    for w in caught:
        warnings.showwarning(w.message , w.category , w.filename , w.lineno)
    if is_quota_exceeded(blob):
        _handle_quota(blob , raise_on_quota = raise_on_quota)
    return data

def rq_get_price(code_list, date: int, *, raise_on_quota: bool = False, adjust_type=None) -> Any:
    options = {} if adjust_type is None else {'adjust_type': adjust_type}
    return rq_call(
        rqdatac.get_price, code_list, start_date=str(date), end_date=str(date),
        frequency='1m', expect_df=True, raise_on_quota=raise_on_quota, **options,
    )

def provider_min_frame(data: pd.DataFrame, data_type: MinDataType) -> pd.DataFrame:
    frame = normalize_frame(data).rename(columns={'total_turnover': 'amount', 'order_book_id': 'code'})
    if data_type == MinDataType.SEC:
        frame['code'] = frame['code'].str.replace('.XSHE', '.SZ', regex=False).str.replace(
            '.XSHG', '.SH', regex=False,
        )
    frame['datetime'] = pd.to_datetime(frame['datetime'])
    frame['time'] = frame['datetime'].dt.strftime('%H%M')
    frame['date'] = frame['datetime'].dt.strftime('%Y%m%d')
    return frame

def _require_rq_init() -> None:
    """Initialize for backfill and propagate quota or setup errors."""
    if not rq_call(lambda: RQInitializer.init(raise_on_quota=True), raise_on_quota=True):
        raise RuntimeError('RCQuant could not initialize the provider')

def rcquant_instrument_list(
    date: int, data_type: MinDataType, *, raise_on_quota: bool = False, strict: bool = False,
) -> pd.DataFrame:
    secdf = load_list(date , data_type)
    if secdf is not None: 
        return secdf
    if strict:
        _require_rq_init()
    elif not RQInitializer.init(raise_on_quota=raise_on_quota):
        return pd.DataFrame()
    secdf = rq_call(rqdatac.all_instruments, type=data_type.instrument, date=str(date),
                    raise_on_quota=raise_on_quota)
    if strict and not isinstance(secdf, pd.DataFrame):
        raise ValueError(f'{date} {data_type}: invalid RCQuant instrument response')
    if not isinstance(secdf, pd.DataFrame) or secdf.empty:
        return pd.DataFrame()
    # Instrument identity is provided by order_book_id. The provider's row
    # positions can reflect filters applied to the full instrument inventory.
    if ('order_book_id' in secdf and not isinstance(secdf.index, pd.MultiIndex)
            and secdf.index.name is None and pd.api.types.is_integer_dtype(secdf.index.dtype)):
        secdf = secdf.reset_index(drop=True)
    else:
        secdf = normalize_frame(secdf)
    if 'order_book_id' not in secdf:
        raise ValueError(f'{date} {data_type}: RCQuant instruments missing order_book_id')
    secdf = secdf.rename(columns={'order_book_id': 'code'})
    if 'status' in secdf.columns:
        secdf['is_active'] = secdf['status'] == 'Active'
    else:
        secdf['is_active'] = True
    if strict:
        write_list(secdf, date, data_type, atomic=True)
    else:
        write_list(secdf, date, data_type)
    return secdf

def rcquant_trading_dates(start : int , end : int) -> Dates:
    if not RQInitializer.init(): 
        return Dates()
    return Dates([int(td.strftime('%Y%m%d')) for td in rqdatac.get_trading_dates(start, end, market='cn')])

class RcquantMinBarDownloader(Base.BasicUpdater):
    UPDATE_ALIAS = 'download'
    ACCEPTABLE_UPDATE_TYPES = (Base.UpdateType.UPDATE, )

    @classmethod
    def parse_update_input(cls , *args , **kwargs) -> dict[str , Any]:
        return super().parse_update_input(*args , key='rcquant_min' , **kwargs)

    @classmethod
    def proceed_update(
        cls , start : int , end : int , * ,
        first_n : int = -1 ,
        data_types : Sequence[MinDataType | str] | None = None ,
        overwrite : bool = False ,
        **kwargs
    ) -> Base.UpdateFlag:
        updater = cls(indent = cls.logger.indent + 1 , vb_level = cls.logger.vb_level + 1)
        return updater.download_since_last_data(
            start = start , end = end , first_n = first_n ,
            data_types = data_types , overwrite = overwrite ,
        )

    def download_since_last_data(
        self , start : int , end : int , first_n : int = -1 ,
        data_types : Sequence[MinDataType | str] | None = None ,
        overwrite : bool = False ,
    ) -> Base.UpdateFlag:
        flags = Base.UpdateFlagList()
        selected = list(MinDataType) if data_types is None else [MinDataType(dt) for dt in data_types]
        if (MACHINE.platform_server and MinDataType.SEC in selected
                and first_n <= 0 and end >= SEC_NONE_START):
            from .sec_none_migration import collect_daily_actions_through

            try:
                if collect_daily_actions_through(end):
                    flags += Base.UpdateFlag.SUCCESS
            except QuotaExceeded:
                self.logger.warning('RcQuant quota reached during stock corporate-action collection')
                return Base.UpdateFlag.FAILED
            except Exception as exc:
                self.logger.error(f'RcQuant stock corporate-action collection failed: {exc}')
                flags += Base.UpdateFlag.FAILED
        for data_type in selected:
            try:
                flags += self.download(start , end , data_type , first_n , overwrite = overwrite)
            except Exception as e:
                self.logger.error(f'RcQuant {data_type} minbar failed: {e}')
                flags += Base.UpdateFlag.FAILED
                continue

        return flags.summarize()

    def download(
        self , start : int , end : int , data_type : MinDataType | None = None ,
        first_n : int = -1 , * , overwrite : bool = False ,
    ) -> Base.UpdateFlag:
        assert data_type is not None , 'data_type is required'
        flags = Base.UpdateFlagList()
        dates = target_dates(data_type , start , end , overwrite = overwrite)
        if dates.empty: 
            self.logger.skipping(f'RcQuant {data_type} bar min is up to date')
            flags += Base.UpdateFlag.SKIPPED
        else:
            marks : list[bool] = []
            for dt in dates:
                mark = self.rcquant_bar_min(dt , data_type , first_n)
                if not mark: 
                    self.logger.alert1(f'Download RcQuant {data_type} bar min {dt} failed')
                marks.append(mark)
            if all(marks):
                self.logger.success(f'Download RcQuant {data_type} bar min at {dates}')
                flags += Base.UpdateFlag.SUCCESS
            else:
                flags += Base.UpdateFlag.FAILED

        if first_n > 0:
            return flags.summarize()
        dates = x_mins_target_dates(data_type , start , end , overwrite = overwrite)
        if dates.empty: 
            flags += Base.UpdateFlag.SKIPPED
        else:
            for dt in dates:
                with date_lock(RQ_PATH, data_type, dt):
                    RcquantMinBarDownloader._publish_missing_periods(self, dt, data_type)
            self.logger.success(f'Transform RcQuant {data_type} X-min bars at {dates}')
            flags += Base.UpdateFlag.SUCCESS
        return flags.summarize()

    @locked_day
    def rcquant_bar_min(
        self , date : int , data_type : MinDataType , first_n : int = -1 ,
        * , raise_on_quota : bool = False , check_sec_quality : bool = False ,
    ) -> bool:    
        sec_min = load_min(date, data_type)
        equity = data_type == MinDataType.SEC
        cutover = equity and date >= SEC_NONE_START
        if sec_min is not None and (not cutover or is_none_min(sec_min)):
            if check_sec_quality and data_type == MinDataType.SEC:
                instruments = rcquant_instrument_list(date, data_type, raise_on_quota=raise_on_quota)
                check_sec_backfill_quality(sec_min, instruments, date)
            RcquantMinBarDownloader._publish_downloaded_min(
                self, sec_min, date, data_type, cutover and first_n <= 0,
            )
            return True

        if not RQInitializer.init(raise_on_quota = raise_on_quota): 
            return False

        instrument_list = rcquant_instrument_list(date, data_type, raise_on_quota=raise_on_quota)
        if instrument_list.empty:
            if check_sec_quality and data_type == MinDataType.SEC:
                check_sec_backfill_quality(None, instrument_list, date)
            return False
        instrument_list = instrument_list.loc[instrument_list['is_active']]
        if equity and date in KNOWN_NATIVE_GAPS:
            instrument_list = instrument_list.loc[~instrument_list['code'].isin(KNOWN_NATIVE_GAPS[date])]
            if instrument_list.empty:
                return False
        if first_n > 0: 
            instrument_list = instrument_list.iloc[:first_n]
        code_list = instrument_list['code'].to_numpy(str)
        data = rq_get_price(code_list, date, raise_on_quota=raise_on_quota,
                            adjust_type='none' if equity else None)
        if isinstance(data , pd.DataFrame) and not data.empty:
            data = provider_min_frame(data, data_type)
            if check_sec_quality and data_type == MinDataType.SEC:
                check_sec_backfill_quality(data, instrument_list, date)
            if equity:
                data[ADJUST_COLUMN] = 'none'
            if cutover and sec_min is not None:
                keys = ['code', 'datetime']
                old_keys = pd.MultiIndex.from_frame(sec_min[keys])
                new_keys = pd.MultiIndex.from_frame(data[keys])
                if not new_keys.is_unique or not old_keys.isin(new_keys).all():
                    raise ValueError(f'{date}: none response is missing stock-minute keys from the old cache')
                raw_path = raw_min_path(date, data_type)
                backup = raw_path.parent / '.pre_backup' / raw_path.name
                backup.parent.mkdir(exist_ok=True)
                if not backup.exists():
                    os.link(raw_path, backup)

            write_min(data , date , data_type)

            RcquantMinBarDownloader._publish_downloaded_min(
                self, data, date, data_type, cutover and first_n <= 0,
            )
            return True
        else:
            if check_sec_quality and data_type == MinDataType.SEC:
                check_sec_backfill_quality(None, instrument_list, date)
            return False

    def _publish_missing_periods(self, date, data_type):
        periods = x_mins_to_update(date, data_type)
        if periods:
            minute = DB.load_pl('trade', src_key(data_type), date, missing_ok=False)
            RcquantMinBarDownloader._publish_periods(self, minute, date, data_type, periods)

    def _publish_periods(self, minute, date, data_type, periods):
        for period in periods:
            _save_bar(trade_min_reform_pl(minute, period), 'trade', src_key(data_type, period),
                      date, indent=self.indent + 1, vb_level=self.vb_level + 1)

    def _publish_downloaded_min(self, data, date, data_type, rebuild_all):
        minute = self.rcquant_min_to_normal_min(data, data_type)
        kwargs = {'indent': self.indent + 1, 'vb_level': self.vb_level + 1}
        _save_bar(minute, 'trade', src_key(data_type), date, **kwargs)
        if rebuild_all:
            RcquantMinBarDownloader._publish_periods(self, pl.from_pandas(minute), date, data_type, SEC_PERIODS[1:])
            atomic_frame(pd.DataFrame([_raw_identity(date)]), _sec_receipt(date), vb_level='never')

    def rcquant_min_to_normal_min(self , df : pd.DataFrame , data_type : MinDataType) -> pd.DataFrame:
        if data_type != 'sec': 
            return df
        df = df.copy()
        df.loc[:,['open','high','low','close','volume','amount']] = df.loc[:,['open','high','low','close','volume','amount']].astype(float)
        df = secid_adjust(df , ['code'] , drop_old=True)
        df['minute'] = ((df['time'].str.slice(0,2).astype(int) - 9.5) * 60 + df['time'].str.slice(2,4).astype(int)).astype(int) - 1
        df.loc[df['minute'] >= 120 , 'minute'] -= 90
        df['vwap'] = df['amount'] / df['volume'].where(df['volume'] > 0 , np.nan)
        df['vwap'] = df['vwap'].where(df['vwap'].notna() , df['open'])
        df = df.loc[:,['secid','minute','open','high','low','close','amount','volume','vwap','num_trades']].sort_values(['secid','minute']).reset_index(drop = True)
        return df

    @classmethod
    def backfill_sec_min(
        cls , * ,
        force : bool = False ,
        first_n : int = -1 ,
        max_days : int | str | None = SEC_BACKFILL_MAX_DAYS_DEFAULT ,
        **kwargs
    ) -> Base.UpdateFlag:
        """Fill missing equity 1-min bars from the day before daily start back to 20070101.

        Runs newest-missing first, at most ``max_days`` dates per call (default 5).
        None, empty text, "none", and "null" mean unlimited.
        Full downloads stop before saving if either SH or SZ has fewer than five
        stocks with valid minute prices. Sample runs (``first_n > 0``) are exempt.
        Stops immediately on quota exhaustion. ``force`` skips the hour window and
        daily_update gate for manual runs.
        """
        updater = cls(indent = cls.logger.indent + 1 , vb_level = cls.logger.vb_level + 1)
        return updater._backfill_sec_min(force = force , first_n = first_n , max_days = max_days)

    def _backfill_sec_min(
        self , * , force : bool , first_n : int , max_days : int | str | None = SEC_BACKFILL_MAX_DAYS_DEFAULT ,
    ) -> Base.UpdateFlag:
        started_at = CALENDAR.now(bj_tz = True)
        data_type = MinDataType.SEC
        filled : list[int] = []

        def conclude_filled(extra : str | None = None , level : str = 'info') -> None:
            if filled:
                dates_msg = f'RcQuant sec min updated dates ({len(filled)}): {",".join(str(d) for d in filled)}'
            else:
                dates_msg = 'RcQuant sec min updated dates: none'
            msg = f'{extra} | {dates_msg}' if extra else dates_msg
            self.logger.conclude(msg , level = level)

        if not MACHINE.updatable or MACHINE.belong_to_hfm:
            msg = f'RcQuant sec backfill skipped: machine {MACHINE.name} is not eligible'
            self.logger.skipping(msg)
            conclude_filled(msg)
            return Base.UpdateFlag.SKIPPED

        if isinstance(max_days, str):
            max_days = None if max_days.strip().lower() in ('', 'none', 'null') else int(max_days)
        if max_days is not None and max_days <= 0:
            msg = f'RcQuant sec backfill skipped: max_days={max_days}'
            self.logger.skipping(msg)
            conclude_filled(msg)
            return Base.UpdateFlag.SKIPPED

        # Manual runs wait for evening window + successful daily_update unless forced.
        if not force and started_at.hour < 21:
            msg = f'RcQuant sec backfill skipped: BJ hour is {started_at.hour}, window is 21:00-23:59'
            self.logger.skipping(msg)
            conclude_filled(msg)
            return Base.UpdateFlag.SKIPPED

        if not force and not daily_update_succeeded_today():
            msg = 'RcQuant sec backfill skipped: daily_update has not succeeded today'
            self.logger.skipping(msg)
            conclude_filled(msg)
            return Base.UpdateFlag.SKIPPED

        missing = backfill_sec_dates()
        if missing.empty:
            msg = f'RcQuant sec backfill is complete through {SEC_BACKFILL_FLOOR}'
            self.logger.skipping(msg)
            conclude_filled(msg)
            return Base.UpdateFlag.SKIPPED

        # Newest-first; None leaves the date count unlimited (quota/deadline still apply).
        dates = list(reversed(missing))[:max_days]
        self.logger.info(
            f'RcQuant sec backfill up to {len(dates)}/{len(missing)} missing dates '
            f'(max_days={max_days}), newest first, floor={SEC_BACKFILL_FLOOR}'
        )
        n_fail = 0
        for dt in dates:
            if _backfill_deadline_hit(started_at):
                msg = f'RcQuant sec backfill hit midnight deadline after {len(filled)} dates'
                self.logger.alert1(msg)
                conclude_filled(msg , level = 'warning')
                return Base.UpdateFlag.SUCCESS if filled else Base.UpdateFlag.SKIPPED
            try:
                mark = self.rcquant_bar_min(
                    dt , data_type , first_n , raise_on_quota = True , check_sec_quality = first_n <= 0 ,
                )
            except SecBackfillQualityError as e:
                msg = f'RcQuant sec backfill stopped by quality check: {e}; no earlier dates attempted'
                self.logger.alert1(msg)
                conclude_filled(msg , level = 'warning')
                return Base.UpdateFlag.SUCCESS if filled else Base.UpdateFlag.SKIPPED
            except QuotaExceeded as e:
                msg = f'RcQuant quota exceeded after {len(filled)} dates at {dt}: {e}'
                self.logger.alert1(msg)
                conclude_filled(msg , level = 'warning')
                return Base.UpdateFlag.SUCCESS if filled else Base.UpdateFlag.SKIPPED
            if not mark:
                self.logger.alert1(f'Backfill RcQuant sec bar min {dt} failed')
                n_fail += 1
                continue
            if first_n > 0:
                filled.append(dt)
                continue
            with date_lock(RQ_PATH, data_type, dt):
                RcquantMinBarDownloader._publish_missing_periods(self, dt, data_type)
            filled.append(dt)
            self.logger.success(
                f'Backfill RcQuant sec bar min {dt} ({len(filled)}/{len(dates)} this run)'
            )

        if n_fail:
            msg = f'RcQuant sec backfill finished with {len(filled)} ok, {n_fail} failed'
            conclude_filled(msg , level = 'warning')
            return Base.UpdateFlag.FAILED
        msg = f'RcQuant sec backfill filled {len(filled)} dates (max_days={max_days})'
        self.logger.success(msg)
        conclude_filled(msg)
        return Base.UpdateFlag.SUCCESS
