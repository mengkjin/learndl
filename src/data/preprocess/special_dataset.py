"""
Loaders for non-standard datasets that do not fit the generic DB → DataBlock pipeline.

Dongfang L2 characteristics are per security. MASTER index features are
computed on demand and have a single shared row per trading session.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.proj import Base , CALENDAR , DB , Dates
from src.data.util import DataBlock

__all__ = ['SpecialDataSet']

class SpecialDataSet:
    """
    Dispatcher for non-standard DataBlock data sources.

    Each entry in ``candidates`` maps to a dedicated ``load_*`` method.
    Call ``SpecialDataSet.load(key, ...)`` to obtain a ``DataBlock`` for the
    given dataset key.
    """
    candidates = ('dfl2', 'market63', 'market84')

    @classmethod
    def load(
        cls , key : str , * , 
        dates : Base.alias.DateType = None , secid : Base.alias.SecidType = None , 
        start : int | None = None , end : int | None = None ,
        dtype : torch.dtype = torch.float , vb_level : Base.lit.VerbosityLevel = 2
    ) -> DataBlock:
        """
        Load a special dataset as a DataBlock.

        Parameters
        ----------
        key : str
            Dataset identifier.  Must be in ``candidates``.
        dates : array-like, optional
            Explicit list of trading dates (yyyyMMdd ints) to load.
            Mutually exclusive with ``start``/``end``.
        secid : Base.alias.SecidType, optional
            Align per-stock data to this universe. Shared index data always has one row.
        start, end : int, optional
            Date range (yyyyMMdd) used when ``dates`` is not provided.
        dtype : torch dtype
            Cast the result to this dtype (default: ``torch.float``).
        vb_level : Base.lit.VerbosityLevel
            Verbosity level forwarded to the underlying loader.
        """
        if key == 'dfl2':
            return cls.load_dfl2(dates = dates , secid = secid, start = start , end = end , dtype = dtype , vb_level = vb_level)
        if key == 'market84':
            return cls._market(Dates(dates, start, end), dtype=dtype, all_share=True)
        if key == 'market63':
            return cls.load_market63(Dates(dates, start, end), dtype=dtype)
        raise ValueError(f'SpecialModelDataSet {key} is not supported')

    @staticmethod
    def load_market63(dates: Dates, *, dtype: torch.dtype = torch.float) -> DataBlock:
        """Shared [1, dates, 1, 63] after-close state, available only with 60 complete sessions.

        pct_chg is in percentage points. Amount features are the trailing mean
        and population standard deviation divided by today's amount, with the
        mean ratio centered at one. The rolling windows include today.
        """
        return SpecialDataSet._market(dates, dtype=dtype, all_share=False)

    @staticmethod
    def _market(dates: Dates, *, dtype: torch.dtype, all_share: bool) -> DataBlock:
        if not dates:
            return DataBlock()
        windows = (5, 10, 20, 30, 60)
        first = CALENDAR.td(dates.min, 1 - max(windows)).as_int()
        calendar = CALENDAR.range(first, dates.max)
        features: dict[str, pd.Series] = {}
        key = 'market84' if all_share else 'market63'
        indices = [('csi300', '000300.SH'), ('csi500', '000905.SH'), ('csi1000', '000852.SH')]
        if all_share:
            indices.append(('allshare', '000985.CSI'))
        for name, code in indices:
            frame = DB.load('index_daily', code)
            date_key = 'trade_date' if 'trade_date' in frame else 'date'
            missing = {date_key, 'pct_chg', 'amount'} - set(frame.columns)
            if missing:
                raise ValueError(f'{key}: {code} missing columns {sorted(missing)}')
            # Reindex before rolling so a missing session invalidates the entire
            # affected history, even for sparse queries and single-day inference.
            frame = frame.set_index(frame[date_key].astype(int))
            frame = frame.loc[frame.index.isin(calendar), ['pct_chg', 'amount']]
            if not frame.index.is_unique:
                raise ValueError(f'{key}: duplicate trading date in {code}')
            frame = frame.reindex(calendar).astype(float).replace([np.inf, -np.inf], np.nan)
            ret = frame['pct_chg']
            amount = frame['amount'].where(frame['amount'] > 0)
            features[f'{name}_ret'] = ret
            for days in windows:
                returns = ret.rolling(days)
                amounts = amount.rolling(days)
                features[f'{name}_ret_mean{days}'] = returns.mean()
                features[f'{name}_ret_std{days}'] = returns.std(ddof=0)
                features[f'{name}_amount_mean{days}'] = amounts.mean() / amount - (0 if all_share else 1)
                features[f'{name}_amount_std{days}'] = amounts.std(ddof=0) / amount
        panel = pd.DataFrame(features).reindex(dates.dates)
        values = torch.as_tensor(panel.to_numpy(), dtype=dtype)[None, :, None, :]
        return DataBlock(values, np.array([0]), dates.dates, panel.columns.to_numpy())

    @classmethod
    def load_dfl2(
        cls , dates : Base.alias.DateType = None , secid : Base.alias.SecidType = None , 
        start : int | None = None , end : int | None = None , 
        dtype : torch.dtype = torch.float , vb_level : Base.lit.VerbosityLevel = 2
    ) -> DataBlock:
        """
        Load Dongfang L2 characteristics (``sellside/dongfang.l2_chars``) as a DataBlock.

        ``dates`` or at least one of ``start``/``end`` must be provided.
        The block is cast to ``dtype`` (default ``torch.float``) and optionally
        re-indexed to ``secid`` via :meth:`DataBlock.align_secid`.
        """
        dates = Dates(dates , start , end)
        block = DataBlock.load_raw('sellside', 'dongfang.l2_chars', dates = dates).to(dtype)
        if secid is not None:
            block = block.align_secid(secid , inplace = True)
        return block
