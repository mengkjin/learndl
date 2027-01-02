"""Trade preprocessors."""
from __future__ import annotations

__all__ = [
    'PrePro_day',
    'PrePro_dayohlcv',
    'PrePro_15m',
    'PrePro_15mraw',
    'PrePro_30m',
    'PrePro_30mcont',
    'PrePro_15mt',
    'PrePro_30mt',
    'PrePro_week',
]
from collections.abc import Callable

import numpy as np
import torch
from src.proj import CALENDAR
from src.data.util import DataBlock
from src.data.loader import BlockLoader
from ..core import TradePreProcessor
from .registry import TRADE_ALLOW_INACTIVE

class _VwapInfClosePreProcessor(TradePreProcessor):
    """Repair only infinite VWAP, before transforms and after the final cast."""
    def _repair_vwap_inf(self, block: DataBlock, stage: str) -> None:
        if block.empty or not {'vwap', 'close'}.issubset(block.feature):
            return
        i_vwap, i_close = [list(block.feature).index(f) for f in ('vwap', 'close')]
        observer = getattr(self, 'vwap_inf_repair_observer', None)
        for start in range(0, len(block.date), 64):
            values = block.values[:, start:start + 64]
            vwap, close = values[..., i_vwap], values[..., i_close]
            mask = torch.isinf(vwap)
            if not mask.any():
                continue
            finite_close = torch.isfinite(close)
            if observer is not None:
                observer({'stage': stage, 'start': int(block.date[start]),
                          'end': int(block.date[min(start + 63, len(block.date) - 1)]),
                          'inf_count': int(mask.sum()),
                          'close_nonfinite': int((mask & ~finite_close).sum())})
            # Invalid close stays missing; never copy an Inf into VWAP.
            vwap[mask] = torch.where(finite_close[mask], close[mask], torch.nan)

    def process_blocks(self, blocks: dict[str, DataBlock]) -> DataBlock:
        for source, block in blocks.items():
            self._repair_vwap_inf(block, f'source:{source}')
        block = super().process_blocks(blocks)
        self._repair_vwap_inf(block, 'processed_float32')
        return block

class PrePro_day(TradePreProcessor):
    """Daily adjusted OHLCV preprocessor (key: ``'day'``).  Applies adjfactor to price columns."""
    AllowInactive : bool = TRADE_ALLOW_INACTIVE
    def block_loaders(self , **kwargs) -> dict[str,BlockLoader]:
        final_feat = self.final_feat() or []
        day = BlockLoader('trade', 'day', ['adjfactor', *final_feat], **kwargs)
        return {'day':day}

    def process(self , blocks):
        """Apply price adjustment and return the result."""
        return blocks['day'].adjust_price()


class PrePro_dayohlcv(PrePro_day):
    """On-demand adjusted daily prices and share volume on the same security grid."""

    ENABLED = False  # Query the existing trade/day source, without another scheduled dump.
    columns = ('open', 'close', 'high', 'low', 'vwap', 'volume')
    observe_factor_day: Callable[[int], None] | None = None

    def final_feat(self) -> list[str]:
        return list(self.columns)

    def process(self, blocks: dict[str, DataBlock]) -> DataBlock:
        block = blocks['day']
        missing = {'adjfactor', *self.columns} - set(block.feature)
        if missing:
            raise ValueError(f'dayohlcv missing trade/day columns: {sorted(missing)}')
        factor = block.price_factors(observe_day=self.observe_factor_day)
        valid = torch.isfinite(factor) & (factor > 0)
        # adjust_price normally substitutes close for missing VWAP. Keep gaps
        # observable for the complete-window Alpha schedules.
        valid &= torch.isfinite(block.loc(feature=['vwap']))
        # trade/day stores volume in thousands of shares. Preserve VWAP × shares.
        block.adjust_price(adjfactor=False, multiply=factor).adjust_volume(
            multiply=1000., divide=factor.masked_fill(~valid, 1.), vol_feat=['volume'],
        )
        block = block.align_feature(self.columns, inplace=True)
        valid &= (block.values > 0).all(-1, keepdim=True) & torch.isfinite(block.values).all(-1, keepdim=True)
        block.values.masked_fill_(~valid, torch.nan)
        return block


class _AdjustedMinuteBars(_VwapInfClosePreProcessor):
    bar_key: str
    db_key: str
    bar_features: tuple[str, ...] = ('close', 'high', 'low', 'open', 'volume', 'vwap')
    AllowInactive : bool = TRADE_ALLOW_INACTIVE
    def block_loaders(self , **kwargs) -> dict[str,BlockLoader]:
        return {
            self.bar_key : BlockLoader('trade', self.db_key, list(self.bar_features), **kwargs) ,
            'day' : BlockLoader('trade', 'day', ['turn_fl', 'preclose'], **kwargs)}

    def process(self , blocks):
        data_block = blocks[self.bar_key]
        db_day     = blocks['day'].align(data_block.secid , data_block.date , inplace = True)
        data_block = data_block.adjust_price(divide = db_day.loc(feature = 'preclose'))
        return self.allocate_turn_fl_by_bar_volume(data_block , db_day.loc(feature = 'turn_fl'))

class PrePro_15m(_AdjustedMinuteBars):
    """
    15-minute bar preprocessor (key: ``'15m'``).

    Prices are divided by the daily pre-close. Volume is converted to free-float
    turnover by allocating day ``turn_fl`` according to each bar's share of the
    day's intraday volume sum (avoids day/minute volume unit mismatch), then
    clipped at 200%. The ``volume`` feature is renamed to ``turn_fl``.
    """
    bar_key = '15m'
    db_key = '15min'

class PrePro_15mraw(TradePreProcessor):
    """
    Raw 15-minute OHLCV bars (key: ``'15mraw'``).

    Keep raw prices and volume; window normalisation happens at model input.
    """
    AllowInactive : bool = TRADE_ALLOW_INACTIVE

    def final_feat(self) -> list[str]:
        # The parent expects turn_fl, which would discard volume and insert NaNs.
        return ['open', 'close', 'high', 'low', 'vwap', 'volume']

    def block_loaders(self , **kwargs) -> dict[str,BlockLoader]:
        return {
            '15m' : BlockLoader('trade', '15min', ['close', 'high', 'low', 'open', 'volume', 'vwap'], **kwargs)}

    def process(self , blocks):
        data_block = blocks['15m']
        return data_block

    def process_blocks(self, blocks):
        # Run after the base float32 cast so cast-induced Inf is covered too.
        block = super().process_blocks(blocks)
        if block.empty:
            return block
        observer = getattr(self, 'vwap_inf_observer', None)
        if observer is not None:
            observer(block)  # Autofix records the evidence before replacement.
        i_vwap, i_close, i_volume = [list(block.feature).index(f) for f in ('vwap', 'close', 'volume')]
        for start in range(0, len(block.date), 64):
            values = block.values[:, start:start + 64]
            vwap, close = values[..., i_vwap], values[..., i_close]
            fallback = torch.isinf(vwap) | (values[..., i_volume] == 0)
            values[..., i_vwap] = torch.where(
                fallback, torch.where(torch.isfinite(close), close, torch.nan), vwap)
        return block
    
class PrePro_30m(_AdjustedMinuteBars):
    """30-minute bar preprocessor (key: ``'30m'``).  Same normalisation as ``PrePro_15m``."""
    bar_key = '30m'
    db_key = '30min'

class PrePro_30mcont(_VwapInfClosePreProcessor):
    """30-minute bar preprocessor (key: ``'30mcont'``).  Only convert volume to turn_fl."""
    AllowInactive : bool = TRADE_ALLOW_INACTIVE
    def block_loaders(self , **kwargs) -> dict[str,BlockLoader]:
        return {
            '30m' : BlockLoader('trade', '30min', ['close', 'high', 'low', 'open', 'volume', 'vwap'], **kwargs) ,
            'day' : BlockLoader('trade', 'day', ['turn_fl'], **kwargs)}

    def process(self , blocks): 
        data_block = blocks['30m']
        db_day     = blocks['day'].align(data_block.secid , data_block.date , inplace = True)
        return self.allocate_turn_fl_by_bar_volume(data_block , db_day.loc(feature = 'turn_fl'))
    
def standardize_num_trades(counts: torch.Tensor) -> torch.Tensor:
    """Normalize each bar using the previous 20 sessions of that same bar."""
    logged = torch.where(counts >= 0, counts.double().log1p(), torch.nan)
    valid = logged.isfinite()
    logged = logged.masked_fill(~valid, 0.)

    def prior_sum(values):
        cumulative = torch.nn.functional.pad(values.cumsum(dim=1), (0, 0, 1, 0))
        previous = cumulative[:, :-1]
        return previous - torch.nn.functional.pad(previous, (0, 0, 20, 0))[:, :previous.shape[1]]

    n = prior_sum(valid.double())
    mean = prior_sum(logged) / n.clamp_min(1)
    variance = (prior_sum(logged.square()) / n.clamp_min(1) - mean.square()).clamp_min(0)
    z = torch.where(variance > 1e-12, (logged - mean) / variance.sqrt(), 0.)
    return z.masked_fill(~valid | (n < 10), torch.nan).to(counts.dtype)


class _TradeCount(_AdjustedMinuteBars):
    CalculationWindow = 21

    bar_features = (*_AdjustedMinuteBars.bar_features, 'num_trades')

    def process(self , blocks):
        bars = super().process(blocks).align_feature(self.final_feat(), inplace=True)
        bars.values[..., -1] = standardize_num_trades(bars.values[..., -1])
        return bars

    def final_feat(self):
        return [*super().final_feat(), 'num_trades']


class PrePro_15mt(_TradeCount, PrePro_15m):
    """15-minute features with standardized trade counts."""


class PrePro_30mt(_TradeCount, PrePro_30m):
    """30-minute features with standardized trade counts."""
    
class PrePro_week(_VwapInfClosePreProcessor):
    """
    5-day rolling OHLCV preprocessor (key: ``'week'``).

    Reshapes daily bars into a (N_secid, N_date, 5, N_feature) tensor where
    the inday dimension holds the trailing 5 days.  Prices are normalised by
    the Monday (inday=0) pre-close so the window is stationary across weeks.
    """
    Weekdays = 5
    AllowInactive : bool = TRADE_ALLOW_INACTIVE
    def block_loaders(self , **kwargs) -> dict[str,BlockLoader]:
        final_feat = self.final_feat() or []
        day = BlockLoader('trade', 'day', ['adjfactor', 'preclose', *final_feat], **kwargs)
        return {'day':day}
    
    def load_blocks(self , start = None , end = None , secid = None , **kwargs):
        if start is not None and start < 0: 
            start = 2 * start
        elif start is not None and start > 0:
            start = CALENDAR.td(start , -self.Weekdays + 1).td
        blocks : dict[str,DataBlock] = {}
        date = CALENDAR.range(start , end)
        block_loaders = self.block_loaders(indent = self.indent + 1 , vb_level = self.vb_level + 3)
        for src_key , loader in block_loaders.items():
            blocks[src_key] = loader.load(start , end , **kwargs).align_secid_date(secid , date , inplace = True)
            secid = blocks[src_key].secid
        return blocks
    
    def process(self , blocks): 
        data_block = blocks['day'].adjust_price(ffill = True).adjust_volume(ffill = True)

        new_values = np.full(np.multiply(data_block.shape,(1, 1, self.Weekdays, 1)),np.nan)
        for i in range(self.Weekdays): 
            new_values[:,self.Weekdays-1-i:,i] = data_block.values[:,:len(data_block.date)-self.Weekdays+1+i,0]
        new_block = DataBlock(values = new_values , secid = data_block.secid , date = data_block.date , feature = data_block.feature)
        new_block = new_block.adjust_price(adjfactor = False , divide=new_block.loc(inday = 0,feature = 'preclose'))
        return new_block
    
