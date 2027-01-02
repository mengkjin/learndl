"""
Daily market data access singleton for the Chinese A-share market.

Provides adjusted OHLCV, valuation, moneyflow, and limit data from the
``trade`` database.  Exported as the ``TRADE`` singleton.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from contextlib import contextmanager
from contextvars import ContextVar
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from typing import Any , Literal , cast

from src.proj import CALENDAR , DB , Base , Dates , Logger
from src.proj.db.io.snapshot import snapshot_active, snapshot_read_path
from src.data.util import INFO
from src.data.util.prices.factors import effective_factors

from .access import DateDataAccess

__all__ = ['TRADE', 'delisted_price_grace']

QuoteField = Literal['adjfactor','open','high','low','close','amount','volume', 
'vwap','status','limit','pctchange','preclose','turn_tt', 'turn_fl','turn_fr'] | str
AdjPriceField = Literal['open','high','low','close','vwap'] | str
ValField = Literal['turnover_rate','turnover_rate_f','volume_ratio','pe','pe_ttm','pb',
'ps','ps_ttm','dv_ratio','dv_ttm','total_share','float_share','free_share','total_mv','circ_mv'] | str
MfField = Literal['buy_sm_vol','buy_sm_amount','sell_sm_vol','sell_sm_amount','buy_md_vol',
'buy_md_amount','sell_md_vol','sell_md_amount','buy_lg_vol','buy_lg_amount','sell_lg_vol',
'sell_lg_amount','buy_elg_vol','buy_elg_amount','sell_elg_vol','sell_elg_amount','net_mf_vol',
'net_mf_amount'] | str
LimitField = Literal['up_limit','down_limit','pre_close'] | str
ReturnType = Literal['close' , 'vwap' , 'open' , 'intraday' , 'overnight']
VolumeType = Literal['amount' , 'volume' , 'turn_tt' , 'turn_fl' , 'turn_fr']
MvType = Literal['circ_mv' , 'total_mv']
TurnoverType = Literal['tt' , 'fl' , 'fr']

_missing_price_warnings: OrderedDict = OrderedDict()
_missing_price_lock = Lock()


_delisted_grace: ContextVar[int | None] = ContextVar('delisted_price_grace', default=None)


@contextmanager
def delisted_price_grace(days: int | None):
    """Allow missing held prices from delisting through day N (calendar days, inclusive)."""
    if days is not None and days < 0:
        raise ValueError('delisted price grace must be nonnegative')
    token = _delisted_grace.set(days)
    try:
        yield
    finally:
        _delisted_grace.reset(token)


def _warn_missing_price(date, secid, path, version, field):
    from src.data.util.prices.adjusted import cached_listing_description

    try:
        desc = cached_listing_description()
        records = desc.loc[desc.secid.eq(secid), ['list_dt', 'delist_dt']]
        days = _delisted_grace.get()
        if days is not None:
            started = records.loc[~records.list_dt.gt(date).fillna(False)]
            ends = started.delist_dt
            if (not ends.empty and ends.notna().all() and ends.between(1, date).all()
                    and int(ends.max()) >= CALENDAR.cd(date, -days)):
                return
        intervals = records.to_dict('records')
    except (ValueError, OSError):
        intervals = []
    key = date, secid, path, version
    with _missing_price_lock:
        if key in _missing_price_warnings:
            _missing_price_warnings.move_to_end(key)
            return
        _missing_price_warnings[key] = None
        if len(_missing_price_warnings) > 32768:
            _missing_price_warnings.popitem(last=False)
    Logger.warning(f'adjprice date={date} missing holdings secid={secid} endpoint={field} '
                   f'listing_intervals={intervals}; portfolio return uses zero')


class TradeDataAccess(DateDataAccess):
    """
    Singleton data access object for daily Chinese A-share market data.

    Covers four database tables (``DB_KEYS``):
    - ``trd``   : OHLCV, adjfactor, pctchange, preclose, turnover
    - ``val``   : valuation multiples (PE/PB/PS), market cap, shares outstanding
    - ``mf``    : money flow (large/medium/small buy-sell volumes and amounts)
    - ``limit`` : daily limit-up / limit-down prices
    - ``adj``   : halt-filled adjfactor-adjusted OHLC/VWAP (``trade/adjprice``)

    Access via the module-level ``TRADE`` singleton.
    """
    MAX_LEN = 5000
    DB_SRC = 'trade'
    DB_KEYS = {
        'trd' : 'day' ,
        'val' : 'day_val' ,
        'mf' : 'day_moneyflow' ,
        'limit' : 'day_limit' ,
        'adj' : 'adjprice' ,
    }
    
    def data_loader(self , date , data_type) -> pd.DataFrame:
        """Load a single-date slice for ``data_type`` from the database."""
        df = DB.load(self.DB_SRC , self.DB_KEYS[data_type] , date , vb_level = 'never')
        return df

    def closest_date(self , data_type : str , date : int | None = None) -> int:
        """Return the most recent date available in the DB for ``data_type``, optionally capped at ``date``."""
        dates = DB.dates(self.DB_SRC , self.DB_KEYS[data_type])
        dates = dates.slice(end = date)
        return dates.max if dates else -1

    def db_loads_callback(self , df : pd.DataFrame , db_src : str , db_key : str):
        """Populate collections from an already loaded data frame."""
        if df.empty or db_src != self.DB_SRC:
            return
        for data_type , data_key  in self.DB_KEYS.items():
            if data_key == db_key:
                self.collections[data_type].add_long_frame(df.set_index(self.DATE_KEY))

    def loads(self , dates : Base.alias.DateType , data_type : str):
        dates = Dates(dates).to_td()
        if dates.empty:
            return
        df = DB.loads(self.DB_SRC , self.DB_KEYS[data_type] , dates , vb_level = 'never')
        self.collections[data_type].add_long_frame(df.set_index(self.DATE_KEY))

    def get_val(self , date , field = None) -> pd.DataFrame:
        """Return valuation data for a single ``date`` (convenience wrapper)."""
        return self.get(date , 'val' , field)

    def get_trd(self , date , field = None) -> pd.DataFrame:
        """Return trade (OHLCV) data for a single ``date`` (convenience wrapper)."""
        return self.get(date , 'trd' , field)

    def get_mf(self , date , field = None) -> pd.DataFrame:
        """Return money-flow data for a single ``date`` (convenience wrapper)."""
        return self.get(date , 'mf' , field)

    def get_limit(self , date , field = None) -> pd.DataFrame:
        """Return limit-price data for a single ``date`` (convenience wrapper)."""
        return self.get(date , 'limit' , field)

    def get_adjprice(self , date , field = None) -> pd.DataFrame:
        """Return halt-filled adjfactor-adjusted OHLC/VWAP for a single ``date``."""
        if snapshot_active():
            # A frozen panel must neither come from nor populate the live cache.
            frame = self.data_loader(int(date), 'adj').assign(date=int(date)).set_index('date')
            return frame if field is None or frame.empty else frame.loc[:, Base.ensure_name_list(field, [])]
        return self.get(int(date), 'adj', field)

    def get_adjprice_checked(self, date, secid, field=None) -> pd.DataFrame:
        """Read held prices and warn once per missing price file version."""
        ids = Base.ensure_secid(secid)
        frame = self.get_adjprice(date)
        fields = ([field] if isinstance(field, str) else field)
        holdings = pd.Index([] if ids is None else ids)

        def missing_holdings(panel):
            present = panel
            prices = [name for name in fields or () if name != 'secid']
            if prices and 'secid' in panel:
                values = panel.reindex(columns=prices).to_numpy(dtype=float)
                present = panel.loc[np.all(np.isfinite(values) & (values > 0), axis=1)]
            return holdings.difference(present.secid.tolist() if 'secid' in present else [])

        if len(holdings) and len(missing := missing_holdings(frame)):
            path = Path(snapshot_read_path(DB.path('trade', 'adjprice', int(date))))
            try:
                stat = path.stat()
                version = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
            except FileNotFoundError:
                version = None
            if version is not None and not snapshot_active():
                # Another writer may have replaced the file since this date was cached.
                frame = self.get(int(date), 'adj', overwrite=True)
                missing = missing_holdings(frame)
            for sid in missing:
                _warn_missing_price(int(date), int(sid), str(path), version,
                                    ','.join(fields or []) or 'row')
        return frame if fields is None else frame.reindex(columns=fields)

    def get_adjprice_with_ensure(self, date, secid, field=None) -> pd.DataFrame:
        """Compatibility alias for the read-only holdings check."""
        return self.get_adjprice_checked(date, secid, field)

    def period_return(
        self ,
        d0 : int ,
        d1 : int ,
        price_type : AdjPriceField = 'close' ,
    ) -> pd.DataFrame | None:
        """
        Period return ``p1/p0 - 1`` for names present at ``d0``.

        Prefers ``trade/adjprice`` (halt days already carry last adj price).
        Falls back to ``day * adjfactor`` when adjprice is missing for either date.
        Close returns with d0 <= listing date <= d1 use the listing reference
        price as the denominator; open/vwap retain their endpoint semantics.
        """
        p0 = self._adj_price_col(int(d0) , price_type)
        p1 = self._adj_price_col(int(d1) , price_type)
        if p0 is not None and p1 is not None:
            ret = (p1.reindex(p0.index) / p0.where(p0 != 0) - 1).rename('ret')
            result = ret.to_frame()
        else:
            result = self._period_return_from_day(int(d0) , int(d1) , price_type)
        if price_type != 'close' or int(d0) > int(d1):
            return result
        from .data_vendor import DATAVENDOR
        listing = DATAVENDOR.get_list_day_price(int(d0), int(d1))
        if listing.empty:
            return result
        # Unlike a portfolio return, this explicitly includes listing-day
        # reference-price performance when the query starts on/before the IPO.
        if result is None:
            result = pd.DataFrame(columns=['ret'], index=pd.Index([], name='secid'))
        result = result.reindex(result.index.union(listing.index))
        if p1 is None:
            p1 = self._day_price_col(int(d1), 'close')
        if p1 is not None:
            ending = p1.reindex(listing.index)
            result.loc[listing.index, 'ret'] = (ending.where(ending > 0) / listing.adj_list_price - 1)
        else:
            result.loc[listing.index, 'ret'] = float('nan')
        return result

    def _adj_price_col(self , date : int , price_type : str) -> pd.Series | None:
        df = self.get_adjprice(date , ['secid' , price_type])
        if df is None or df.empty or price_type not in df.columns:
            return None
        return df.set_index('secid')[price_type].astype(float)

    def _day_price_col(self, date: int, price_type: str) -> pd.Series | None:
        """Resolve each endpoint independently, including intervening factor changes."""
        day = self.get_trd(date)
        if day is None or day.empty:
            return None
        if day.secid.duplicated().any():
            raise ValueError(f'Duplicate daily quote at {date}')
        price = day[price_type] * effective_factors(day, date)
        return price.set_axis(pd.Index(day.secid))

    def _period_return_from_day(
        self , d0 : int , d1 : int , price_type : str
    ) -> pd.DataFrame | None:
        """Fallback period return from raw ``day`` quotes × ``adjfactor``."""
        p0 = self._day_price_col(d0, price_type)
        if p0 is None:
            return None
        p1 = self._day_price_col(d1, price_type)
        if p1 is None:
            return None
        # Keep NaN when d1 is missing — adjprice fill is the correct halt treatment.
        ratio = p1.reindex(p0.index) / p0.where(p0 != 0) - 1
        return ratio.rename('ret').to_frame()

    def get_quotes(
        self , start : Base.intDate , end : Base.intDate ,
        field : Base.ArrayLike[QuoteField] ,
        mask = False , pivot = False , drop_old = False , adj_price = True
    ) -> pd.DataFrame:
        """
        Return daily quote data for the requested fields.

        When ``adj_price=True`` (default), price columns (open/high/low/close/vwap/preclose)
        are multiplied by the effective factor. Use ``adj_price=False`` for raw
        prices and raw factors. Use ``mask=True`` to apply the
        listing-date mask.  Use ``pivot=True`` for a (date × secid) wide frame.
        """

        fields = Base.ensure_name_list(field, [])
        prices = [p for p in fields if p in ('open', 'high', 'low', 'close', 'vwap', 'preclose')]
        extra_factor = adj_price and bool(prices) and 'adjfactor' not in fields
        selected = [*fields, 'adjfactor'] if extra_factor else fields
        qte = self.get_specific_data(start, end, 'trd', selected, prev=False, mask=False, pivot=False, drop_old=drop_old)
        if adj_price and 'adjfactor' in selected and not qte.empty:
            # Resolve before the listing mask so masked observations can still
            # anchor a later quote. Never backfill a missing price itself.
            adj = qte['adjfactor'].to_numpy()
            if qte['adjfactor'].isna().any():
                adj = effective_factors(qte[['adjfactor']].reset_index()).to_numpy()
                if not extra_factor:
                    qte['adjfactor'] = adj
            for p in prices:
                qte[p] = qte[p] * adj
        if extra_factor:
            qte = qte.drop(columns='adjfactor')
        if mask and not qte.empty:
            qte = INFO.mask_list_dt(qte)
        if pivot: 
            qte = self.pivot_narrow_table(qte , field)

        if not qte.index.is_unique:
            raise ValueError('quotes index must be unique, got stop here')
        return qte
    
    def get_adjfactor(
        self , start : Base.intDate , end : Base.intDate , pivot = False , drop_old = False
    ) -> pd.DataFrame:
        """Return raw daily factors including gaps, before price adjustment."""
        return self.get_specific_data(
            start , end , 'trd' , 'adjfactor' , prev = False , 
            mask = False , pivot = pivot , drop_old = drop_old)
    
    def get_val_data(
        self , start : Base.intDate , end : Base.intDate ,
        field : Base.ArrayLike[ValField] ,
        prev = True , mask = False , pivot = False , drop_old = False
    ) -> pd.DataFrame:
        """Return valuation data (PE, PB, market cap, etc.) with point-in-time shifting."""
        return self.get_specific_data(start , end , 'val' , field ,
                                      prev = prev , mask = mask , pivot = pivot , drop_old = drop_old)

    def get_mf_data(
        self , start : Base.intDate , end : Base.intDate ,
        field : Base.ArrayLike[MfField] , 
        mask = False , pivot = False , drop_old = False
    ) -> pd.DataFrame:
        """Return money-flow data (large/medium/small buy-sell classifications)."""
        return self.get_specific_data(start , end , 'mf' , field ,
                                      prev = False , mask = mask , pivot = pivot , drop_old = drop_old)

    def get_limit_data(
        self , start : Base.intDate , end : Base.intDate ,
        field : Base.ArrayLike[LimitField] ,
        mask = False , pivot = False , drop_old = False
    ) -> pd.DataFrame:
        """Return limit-price data (daily limit-up / limit-down prices and previous close)."""
        return self.get_specific_data(
            start , end , 'limit' , field ,
            prev = False , mask = mask , pivot = pivot , drop_old = drop_old)
    
    def get_returns(
        self , start : Base.intDate , end : Base.intDate ,
        return_type : ReturnType = 'close' ,
        pivot = True , mask = True
    ) -> pd.DataFrame:
        """
        Return stock returns for ``[start, end]``.

        Return types
        ------------
        ``'close'``
            Daily close-to-close percentage change (``pctchange`` / 100).
        ``'intraday'``
            Intra-day return: ``close / open - 1``.
        ``'overnight'``
            Overnight return: ``open / prev_close - 1``.
        ``'vwap'``, ``'open'``
            Same adjusted quote on consecutive exchange sessions. Missing
            endpoints stay missing, including the first quote after a gap.

        When ``pivot=True`` (default) returns a (date × secid) wide DataFrame.
        When ``mask=True`` applies listing-date masking.
        """
        symbol = 'pctchange'
        if return_type == 'close':
            rets = self.get_quotes(start , end , symbol , mask = False , pivot = False) / 100
        elif return_type == 'intraday':
            rets = self.get_quotes(start , end , ['open' , 'close'] , mask = False , pivot = False)
            rets[symbol] = rets['close'] / rets['open'] - 1
        elif return_type == 'overnight':
            rets = self.get_quotes(start , end , ['open' , 'preclose'] , mask = False , pivot = False)
            rets[symbol] = rets['open'] / rets['preclose'] - 1
        elif return_type in ['vwap' , 'open']:
            # get_quotes already applies the effective daily factor.
            # Match by exchange date, never by the previous available observation.
            quotes = self.get_quotes(CALENDAR.td(start, -1), end, ['adjfactor', return_type])
            dates = quotes.index.get_level_values('date')
            rets = quotes.loc[dates >= start].copy()
            price = quotes[return_type].astype(float)
            price = price.where(np.isfinite(price) & (price > 0))
            previous = pd.MultiIndex.from_arrays([
                CALENDAR.offset(rets.index.get_level_values('date').to_numpy(), -1, 'td'),
                rets.index.get_level_values('secid'),
            ], names=['date', 'secid'])
            rets['adjp'] = price.reindex(rets.index)
            rets[symbol] = rets['adjp'] / price.reindex(previous).to_numpy() - 1
        else:
            raise KeyError(return_type)
        if pivot:
            if return_type in ('open', 'vwap'):
                rets = rets[symbol].unstack('secid')
            else:
                rets = rets.pivot_table(symbol, 'date', 'secid')
        return rets if rets.empty else INFO.mask_list_dt(rets, mask)
    
    def get_volumes(
        self , start : Base.intDate , end : Base.intDate ,
        volume_type : VolumeType = 'volume' , pivot = True , mask = True
    ) -> pd.DataFrame:
        """Return daily trading volume / amount / turnover for the requested type."""
        volumes = self.get_quotes(start , end , volume_type , mask = mask , pivot = pivot)
        return volumes

    def get_turnovers(
        self , start : Base.intDate , end : Base.intDate ,
        turnover_type : TurnoverType = 'fr' , pivot = True , mask = True
    ) -> pd.DataFrame:
        """Return turnover rate (0-1 scale) for ``'tt'`` / ``'fl'`` / ``'fr'`` types."""
        volume_type = cast(VolumeType , f'turn_{turnover_type}')
        turns = self.get_volumes(start , end , volume_type , mask = mask , pivot = pivot) / 100
        return turns

    def get_mv(
        self , start : Base.intDate , end : Base.intDate ,
        mv_type : MvType = 'circ_mv' , prev = True , pivot = False , drop_old = False
    ) -> pd.DataFrame:
        """Return circulating or total market cap (unit: 万元 / 10,000 CNY)."""
        mv = self.get_val_data(start , end , mv_type , prev = prev , pivot = pivot , drop_old = drop_old)

        if not mv.index.is_unique:
            self.logger.stdout(mv.index[mv.index.duplicated()])
            raise ValueError('mv index must be unique, got stop here')
        return mv

    def get_market_return(
        self , start : Base.intDate , end : Base.intDate ,
        return_type : ReturnType = 'close'
    ) -> pd.DataFrame:
        """Return the cap-weighted market return series indexed by date."""
        rets = self.get_returns(start , end , return_type = return_type , mask = False , pivot = False)
        weight = self.get_mv(start, end, mv_type='circ_mv', prev=True, pivot=False)['circ_mv']
        weight = weight.reindex(rets.index).astype(float)
        returns = rets['pctchange'].astype(float)
        weight = weight.where(np.isfinite(returns) & np.isfinite(weight) & (weight > 0))
        total = weight.groupby(level='date').sum(min_count=1)
        change = (returns * weight).groupby(level='date').sum(min_count=1)
        return (change / total).rename('market').to_frame()

    def get_market_amount(
        self , start : Base.intDate , end : Base.intDate
    ) -> pd.DataFrame:
        """Return total market trading amount (sum across all stocks) indexed by date."""
        amount = self.get_volumes(start , end , volume_type = 'amount' , mask = False , pivot = False)
        mkt_amt : pd.Series | Any = amount.groupby('date')['amount'].sum()
        return mkt_amt.rename('market').to_frame()
        
TRADE = TradeDataAccess()
