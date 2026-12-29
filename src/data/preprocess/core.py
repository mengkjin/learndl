"""
Preprocessing pipeline base classes for the data pipeline.

``PreProcessor`` subclasses (named ``PrePro_<key>``) are auto-registered in
``PreProcessorMeta.registry`` via the metaclass.  Each subclass transforms raw
database blocks into a normalised ``DataBlock`` for model training or prediction.

Hierarchy
---------
PreProcessor               — abstract base; handles incremental extension/caching
  FactorPreProcessor       — delegates to FactorCategory1Loader (auto factor loading)
  TradePreProcessor        — OHLCV-specific; sets final_feat to TRADE_FEAT
  MicellaneousPreProcessor — fully custom; overrides pre_process entirely
"""
from __future__ import annotations

import gc
import torch
import numpy as np

from abc import abstractmethod , ABCMeta
from collections.abc import Callable
from datetime import datetime
from functools import cached_property
from typing import Any , cast , get_args

from src.proj import CALENDAR , Const , Base , Dates
from src.shared.numeric.basic import INTERSECT_MESH_MAX_BYTES
from src.data.util import DataBlock
from src.data.loader import BlockLoader
from .date_chunk import calendar_year_spans
from src.data.util.mem_trace import log_mem , mesh4d_bytes

__all__ = [
    'PreProcessor', 'FactorPreProcessor', 'TradePreProcessor', 'MicellaneousPreProcessor',
    'FactorLoaderFactory', 'PreProcessorMeta', 'TRADE_FEAT', 'TURN_FL_BAR_CLIP',
]

TRADE_FEAT : tuple[str,...] = ('open','close','high','low','vwap','turn_fl')
# Single-bar free-float turnover cap (percent, same unit as day turn_fl from Tushare *1e5).
TURN_FL_BAR_CLIP : float = 200.0

class PreProcessorMeta(ABCMeta):
    """
    Metaclass for ``PreProcessor`` that auto-registers concrete subclasses.

    A class is registered when:
    - It has no abstract methods remaining (it is concrete).
    - Its name starts with ``'PrePro_'``.

    The registration key is derived from the class name by stripping the
    ``'PrePro_'`` prefix and lowercasing (via ``PreProcessorProperty('key')``).
    """
    registry : dict[str,type[PreProcessor] | Any] = {}
    def __new__(cls , name , bases , dct):
        """Create the class and register it if it satisfies the PrePro_ conditions."""
        new_cls = super().__new__(cls , name , bases , dct)
        abstract_methods = getattr(new_cls , '__abstractmethods__' , None)
        if not abstract_methods and name.startswith('PrePro_'):
            assert name not in cls.registry , f'{name} in module {new_cls.__module__} is duplicated within {cls.registry[name].__module__}'
            cls.registry[getattr(new_cls , 'key')] = new_cls
        return new_cls

class _PPKey:
    """
    return the key of the preprocessor
    """
    def __init__(self):
        """Register which compute method to call (``'key'``, ``'category0'``, or ``'category1``)."""
        self.cache_values = {}

    def __get__(self , instance , owner : type[PreProcessor]) -> str:
        """Return the cached value, computing it on first access per owner class."""
        if owner not in self.cache_values:
            key = str(owner.__qualname__).removeprefix('PrePro_').lower()
            assert '+' not in key , f'{owner.__qualname__} is not a valid preprocessor key , remove the _ in the class name'
            self.cache_values[owner] = key
        return self.cache_values[owner]

class _FactorPPCategory0:
    """
    return the category0 of the preprocessor
    """
    def __init__(self):
        """Register which compute method to call (``'key'``, ``'category0'``, or ``'category1``)."""
        self.cache_values = {}

    def __get__(self , instance , owner : type[FactorPreProcessor]) -> Base.lit.FactorCategory0:
        """Return the cached value, computing it on first access per owner class."""
        if owner not in self.cache_values:
            self.cache_values[owner] = Const.Factor.STOCK.cat1_to_cat0(cast(Base.lit.FactorCategory1, owner.category1))
        return self.cache_values[owner]

class _FactorPPCategory1:
    """
    return the category1 of the preprocessor
    """
    def __init__(self):
        """Register which compute method to call (``'key'``, ``'category0'``, or ``'category1``)."""
        self.cache_values = {}

    def __get__(self , instance , owner : type[FactorPreProcessor]) -> Base.lit.FactorCategory1:
        """Return the cached value, computing it on first access per owner class."""
        if owner not in self.cache_values:
            cat1 = owner.key
            assert cat1 in get_args(Base.lit.FactorCategory1) , f'{cat1} is not in {Base.lit.FactorCategory1}'
            self.cache_values[owner] = cast(Base.lit.FactorCategory1, cat1)
        return self.cache_values[owner]
class PreProcessor(Base.BoundLogger, metaclass=PreProcessorMeta):
    """
    Abstract base class for all data preprocessors.

    Subclasses must implement:
    - ``process(blocks)``         — transforms raw DataBlocks into the output DataBlock.
    - ``block_loaders()``         — returns a dict of ``BlockLoader`` instances.
    - ``final_feat()``            — returns the feature list to retain (or None to keep all).

    Concrete subclasses named ``PrePro_<key>`` are auto-registered at class creation.

    Class Attributes
    ----------------
    ExtentionOverlay : int
        Number of trading days to overlap when extending an existing dump to prevent
        edge-discontinuities from rolling-window calculations.
    CalculationWindow : int
        Extra trading days to load *before* the requested start date so that
        rolling calculations have sufficient history.
    predict_start : int
        Offset from update_to (in trading days, negative) used as the start date in
        ``'predict'`` mode.
    fit_start / hist_start / hist_end : int
        Date range used for ``'fit'`` mode and historical normalisation.
    ENABLED : bool
        If False, ``build`` / batch ``PreProcessorTask`` skip this key. Existing
        dumps remain loadable.
    DateChunkYears : int
        If ``> 0``, ``load_with_extension`` splits missing date spans into
        calendar-year groups of this length, computes each group, then merges
        along date.  ``0`` disables chunking (default).
    ChunkFillNan : float | None
        After date-chunk merges, replace union-alignment NaNs then re-apply
        ``mask``.  ``None`` leaves merge NaNs as-is.
    MemTrace : bool
        Temporary: log process RSS and named object sizes after each chunk
        step so unexpected RAM growth is visible in real time.
    """
    key = _PPKey()
    
    predict_start = -100
    fit_start     = 20070101
    hist_start    = fit_start
    hist_end      = 20161231

    ExtentionOverlay  : int = 10
    CalculationWindow : int = 1  # can be set slightly larger than the calculation window of the factor
    AllowInactive : bool = True
    ENABLED : bool = True
    DateChunkYears : int = 0
    ChunkFillNan : float | None = None
    MaxAllocationBytes : int | None = None
    MemTrace : bool = False

    def __init__(
        self , frame : Base.lit.DataBlockTimeFrame = 'fit' , * , 
        mask : dict[str, Any] | None = None , 
        indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 'max' , **kwargs
    ) -> None:
        """
        Parameters
        ----------
        frame : 'fit' or 'predict'
            Controls the start date and whether dump saving is allowed.
        mask : dict[str,Any] | None
            Masking rules forwarded to ``DataBlock.mask_values``.
            Defaults to ``{'list_dt': 91}`` (blank first 91 days post-IPO).
        """
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.frame : Base.lit.DataBlockTimeFrame = frame
        self.mask = mask or {'list_dt': 91}
        self.load_start = self.start_date(frame)
        self.load_end   = CALENDAR.updated()

    def __repr__(self):
        """Return the class name as the string representation."""
        return f'{self.__class__.__name__}'

    @cached_property
    def enable_saving(self) -> bool:
        """Whether this instance is allowed to write dump/norm files to disk."""
        return True

    @abstractmethod
    def process(self, blocks : dict[str,DataBlock]) -> DataBlock: 
        ...
    @abstractmethod
    def block_loaders(self , **kwargs) -> dict[str,BlockLoader]: 
        ...
    @abstractmethod
    def final_feat(self) -> list[str] | None: 
        ...

    @classmethod
    def start_date(cls , frame : Base.lit.DataBlockTimeFrame = 'predict') -> int:
        """Return the absolute start date (yyyyMMdd int) for the given ``frame``."""
        return CALENDAR.td(CALENDAR.updated() , cls.predict_start).td if frame == 'predict' else cls.fit_start

    def load_blocks(self , start = None , end = None , secid : Base.alias.SecidType = None , **kwargs) -> dict[str,DataBlock]:
        """
        Load raw DataBlocks from all registered ``block_loaders``.

        Aligns each block to (secid, date) before returning.  The secid from the
        first block is used to constrain all subsequent blocks.
        """
        loaders = self.block_loaders(indent = self.indent + 1 , vb_level = self.vb_level + 3)
        
        blocks : dict[str,DataBlock] = {}
        date = CALENDAR.range(start , end)
        for src_key , loader in loaders.items():
            blocks[src_key] = loader.load(start , end , **kwargs)
            blocks[src_key] = blocks[src_key].align_secid_date(secid , date , inplace = True)
            secid = blocks[src_key].secid
        return blocks
    
    def process_blocks(self, blocks : dict[str,DataBlock]) -> DataBlock:
        """
        Call ``process(blocks)`` with numpy error suppression and apply final feature alignment.

        Returns an empty DataBlock if any input block is empty.
        Casts float64 panels to float32 so NN dumps match model weights.
        """
        if any([block.empty for block in blocks.values()]):
            return DataBlock()
        np.seterr(invalid = 'ignore' , divide = 'ignore')
        data_block = self.process(blocks)
        data_block = data_block.align_feature(self.final_feat() , inplace = True)
        if (
            data_block.values is not None
            and isinstance(data_block.values , torch.Tensor)
            and data_block.values.dtype == torch.float64
        ):
            data_block = data_block.to(torch.float32)
        np.seterr(invalid = 'warn' , divide = 'warn')
        return data_block

    def pre_process(
        self , start : int | None = None , end : int | None = None , * , 
        secid : Base.alias.SecidType = None , **kwargs
    ) -> DataBlock:
        """
        Load raw blocks, apply the transformation, slice to [start, end], and apply masking.

        This is the core compute path.  Called by ``load_with_extension`` for each
        missing date span.  Does not touch the disk.
        """
        if start is None:
            start = self.fit_start if self.frame == 'fit' else self.predict_start
        if end is None:
            end = self.load_end
        if start > end:
            return DataBlock()

        with self.logger.timer(f'{self.key} blocks loading' , vb = 3 , enter_vb = 4):
            load_start = CALENDAR.td(start , -self.CalculationWindow + 1).td
            block_dict = self.load_blocks(load_start, end, secid = secid)

        with self.logger.timer(f'{self.key} blocks process' , vb = 3):
            block = self.process_blocks(block_dict)
            block = block.slice_date(start , end)

        with self.logger.timer(f'{self.key} blocks masking' , vb = 3):   
            block = block.mask_values(mask = self.mask)
            
        return block

    def load(self , dates : Base.alias.DateType, * , secid : Base.alias.SecidType = None) -> DataBlock:
        """Load data for the given dates, disabling dump saving (query mode)."""
        return self.load_with_extension(dates_for_query = dates , secid = secid)

    def load_dump(self , reconstruct : bool = False , rollback_date : int | None = None) -> DataBlock:
        """Load the preprocessed dump from disk; returns empty DataBlock if not found."""
        if not self.dump_exists() or reconstruct:
            return DataBlock()
        with self.logger.timer(f'{self.key} dumped loading' , vb = 2):
            block = DataBlock.load_dump(category = 'preprocess' , preprocess_key = self.key , frame = self.frame)
            if rollback_date:
                block = block.slice_date(None , rollback_date - 1)
        return block

    def save_dump(self , block : DataBlock) -> None:
        """Save the block as a preprocessed dump if ``enable_saving`` is True."""
        if not self.enable_saving:
            return
        with self.logger.timer(f'{self.key} blocks dumping' , vb = 3):
            block.set_flags(category = 'preprocess' , preprocess_key = self.key , frame = self.frame).save_dump()
            from .resume_window import RESUME_KEYS, publish_window
            if self.key in RESUME_KEYS and not block.empty:
                path = DataBlock.path_preprocess(self.key, self.frame)
                publish_window(path, block.values.detach().cpu().numpy(), block.date, block.secid, block.feature)

    def dump_exists(self) -> bool:
        """Return True if a preprocessed dump file already exists on disk."""
        return DataBlock.path_preprocess(self.key , self.frame).exists()

    def save_norm(self , block : DataBlock) -> None:
        """Compute and save historical normalisation statistics for this key (fit mode only)."""
        if self.frame != 'fit' or not self.enable_saving:
            return
        from src.data.preprocess.hist_norm import PreProHistNorm
        with self.logger.timer(f'{self.key} blocks norming' , vb = 3):
            PreProHistNorm.calculate(block , self.key , self.hist_start , self.hist_end)

    def load_with_extension(
        self , dates_for_query : Base.alias.DateType = None, * , 
        secid : Base.alias.SecidType = None , reconstruct : bool = False , rollback_date : int | None = None
    ) -> DataBlock:
        """
        load data with extension , try dumped data first , then extend to the end date
        Args:
            dates_for_query: the dates to query the data for , if supplied, this is not an update mission so enable_dump_save is set to False
        Returns:
            tuple[DataBlock , bool]: the data block and a boolean indicating if the data is extended
        """
        block = self.load_dump(reconstruct = reconstruct , rollback_date = rollback_date)
        
        block = block.align_secid(secid , inplace = True)

        dates_for_query = Dates(dates_for_query)
        if dates_for_query.empty:
            start , end = self.load_start , self.load_end
            if not block.empty and rollback_date is None:
                # The current dump may have advanced since this builder was created.
                end = max(end, int(block.date[-1]))
        else:
            start , end = dates_for_query.min , dates_for_query.max
            self.enable_saving = False
        block = block.slice_date(start , end)

        if not block.empty:
            block_start , block_end = block.date[0] , block.date[-1]
            if block_end >= end and block_start <= start:
                return block
            
        span_tuples : list[tuple[int,int]] = []
        meaningful_dates = block.meaningful_dates
        if not len(meaningful_dates):
            span_tuples.append((start , end))
        else:
            block_start = meaningful_dates[0] if dates_for_query else block.date[0]
            block_end = meaningful_dates[-1]
            previous_day = CALENDAR.td(block_start, -1).td
            if start <= previous_day:
                span_tuples.append((start, previous_day))
            if end > block_end:
                overlap_start = CALENDAR.td(block_end , -self.ExtentionOverlay + 1).td
                span_tuples.append((max(start, overlap_start), end))

        extentions : list[DataBlock] = []
        chunk_years = int(self.DateChunkYears or 0)
        for span_start , span_end in span_tuples:
            chunks = calendar_year_spans(span_start , span_end , chunk_years) if chunk_years > 0 else [(span_start , span_end)]
            for chunk_start , chunk_end in chunks:
                span_load_start = CALENDAR.td(chunk_start , -self.CalculationWindow + 1).td
                if chunk_years > 0:
                    self.logger.stdout(
                        f'{self.key} chunk {chunk_start}-{chunk_end} (load from {span_load_start})' ,
                        vb = 2 , add_prefix = False ,
                    )
                    if self.MemTrace:
                        log_mem(self.logger , f'{self.key} chunk-start {chunk_start}-{chunk_end}' , acc = extentions[-1] if extentions else None)
                ext = self.pre_process(span_load_start , chunk_end , secid = secid).slice_date(chunk_start , chunk_end)
                if ext.empty:
                    continue
                if self.MemTrace:
                    log_mem(self.logger , f'{self.key} chunk-year {chunk_start}-{chunk_end}' , year = ext)
                if chunk_years > 0 and extentions:
                    prev = extentions.pop()
                    if self.MaxAllocationBytes is not None:
                        from src.data.util.memory_guard import check_allocation
                        union_shape = (len(np.union1d(prev.secid, ext.secid)), len(np.union1d(prev.date, ext.date)),
                                       int(prev.shape[2]), len(np.union1d(prev.feature, ext.feature)))
                        union_bytes = int(np.prod(union_shape)) * prev.values.element_size()
                        check_allocation(union_bytes + max(prev.values.numel(), ext.values.numel()) * prev.values.element_size(),
                                         f'{self.key} year merge {chunk_start} union={union_shape}', limit=self.MaxAllocationBytes)
                    if self.MemTrace:
                        n = len(np.union1d(prev.secid , ext.secid))
                        t = len(np.union1d(prev.date , ext.date))
                        i = max(int(prev.shape[2]) , int(ext.shape[2]))
                        f = len(prev.feature)
                        elem = int(prev.values.element_size()) if isinstance(prev.values , torch.Tensor) else 4
                        mesh_b = mesh4d_bytes(n , t , i , f)
                        copy_kind = 'mesh' if mesh_b <= INTERSECT_MESH_MAX_BYTES else 'broadcast'
                        log_mem(
                            self.logger , f'{self.key} chunk-merge-{copy_kind} {chunk_start}' ,
                            prev = prev , year = ext ,
                            union = n * t * i * f * elem ,
                            mesh4d = mesh_b ,
                        )
                    ext = DataBlock.merge(
                        [prev , ext] ,
                        inplace = False ,
                        secid_method = 'union' ,
                        date_method = 'union' ,
                        feature_method = 'stack' ,
                    )
                    del prev
                    gc.collect()
                    if self.MemTrace:
                        log_mem(self.logger , f'{self.key} chunk-acc {chunk_start}' , acc = ext)
                extentions.append(ext)
        if not extentions:
            return block 

        with self.logger.timer(f'{self.key} blocks merging' , vb = 2):
            block = block.merge_others(*extentions , inplace = True).slice_date(start , end)
        del extentions
        if chunk_years > 0:
            if self.ChunkFillNan is not None:
                if self.MaxAllocationBytes is not None:
                    from src.data.util.memory_guard import check_allocation
                    check_allocation(block.values.numel() * block.values.element_size(),
                                     f'{self.key} final fill', limit=self.MaxAllocationBytes)
                if self.MemTrace:
                    log_mem(self.logger, f'{self.key} before-final-fill', block=block)
                block = block.fillna(self.ChunkFillNan)
                if self.MemTrace:
                    log_mem(self.logger, f'{self.key} before-final-mask', block=block)
                block = block.mask_values(mask=self.mask)
                if self.MemTrace:
                    log_mem(self.logger, f'{self.key} after-final-mask', block=block)
            gc.collect()
        if self.MemTrace:
            log_mem(self.logger , f'{self.key} load-done' , block = block)
        return block

    def should_be_skipped(self , force_update : bool = False) -> bool:
        """Return True if this processor is disabled or the dump is already fresh."""
        if not self.ENABLED:
            self.logger.skipping(f'[{self.key.upper()}] disabled (ENABLED=False)' , add_prefix = False)
            return True
        modified_time = DataBlock.last_preprocess_time(self.key , self.frame)
        if not force_update and CALENDAR.is_updated_today(modified_time):
            # A historical publication today may still precede today's daily inputs.
            if DataBlock.path_preprocess(self.key, self.frame).suffix == '.mmap':
                last_date = DataBlock.max_data_date(self.key, self.frame)
                if last_date is None or last_date < self.load_end:
                    return False
            time_str = datetime.strptime(str(modified_time) , '%Y%m%d%H%M%S').strftime("%Y-%m-%d %H:%M:%S")
            self.logger.skipping(f'[{self.key.upper()}] already preprocessing at {time_str}!' , add_prefix = False)
            return True
        return False

    def build(
        self , * ,  
        force_build : bool = False , 
        reconstruct : bool = False , 
        rollback_date : int | None = None ,
        confirm : bool = True
    ) -> Base.UpdateFlag:
        """
        Run the building process: extend dump, save dump, save norms.

        Skips if the dump was already updated (unless ``force_build=True``).
        Calls ``load_with_extension(dates_for_query=None)`` which triggers a full
        date-range building from ``load_start`` to ``load_end``.
        """
        if reconstruct:
            self.logger.critical('Reconstructing the preprocessed data...')
            if confirm:
                self.logger.warning('Preprocessing reconstruction requires confirmation at the entry point.')
                return Base.UpdateFlag.FAILED
            force_build = True

        with DataBlock.preprocess_lock(self.key, self.frame):
            return self._build_locked(force_build, reconstruct, rollback_date)

    def _build_locked(self, force_build, reconstruct, rollback_date):
        if self.should_be_skipped(force_build):
            return Base.UpdateFlag.SKIPPED

        tt1 = datetime.now()
        if reconstruct:
            status = 'reconstruct'
        elif rollback_date:
            CALENDAR.check_rollback_date(rollback_date)
            status = f'rollback from {rollback_date}'
        else:
            status = 'update'
        self.logger.stdout(f'{status.upper()} Preprocessed ({self.frame}) of [{self.key.upper()}] start...' , vb = 2 , add_prefix = False)
        data_block = self.load_with_extension(dates_for_query = None , reconstruct = reconstruct , rollback_date = rollback_date)
        
        if self.MemTrace:
            log_mem(self.logger, f'{self.key} before-save', block=data_block)
        self.save_dump(data_block)
        if self.MemTrace:
            log_mem(self.logger, f'{self.key} after-save', block=data_block)
        self.save_norm(data_block)
        
        # gc.collect()
        self.logger.success(
            f'{status.upper()} Preprocessed ({self.frame}) of [{self.key.upper()}] at '
            f'{Dates(data_block.date)} finished! Cost {Base.Since(tt1)}' , 
            add_prefix = False)
        return Base.UpdateFlag.SUCCESS
    
FactorLoaderFactory = Callable[..., BlockLoader]


class FactorPreProcessor(PreProcessor):
    """
    Preprocessor that delegates entirely to ``FactorCategory1Loader``.

    Subclasses only need to be named ``PrePro_<category1>``; the category1 is
    derived automatically from the class name.  No ``process`` or ``block_loaders``
    implementation is required.
    """
    factor_loader: FactorLoaderFactory | None = None
    category0 = _FactorPPCategory0()
    category1 = _FactorPPCategory1()

    def block_loaders(self , **kwargs) -> dict[str,BlockLoader]:
        """Return a loader for all factors in ``category1`` using normalised values."""
        if self.factor_loader is None:
            raise ValueError(f'{self.key} requires a factor category loader')

        return {
            'factor' : self.factor_loader(self.category1 , normalize = True , fill_method = 'drop' , notice_empty = False, **kwargs)}

    def final_feat(self) -> list[str] | None:
        """No feature filtering — return all factors from the loader."""
        return None

    def process(self , blocks : dict[str,DataBlock]) -> DataBlock:
        """Pass the factor block through unchanged."""
        return blocks['factor']

class TradePreProcessor(PreProcessor):
    """
    Preprocessor for daily OHLCV data.

    Restricts output features to ``TRADE_FEAT`` (open/close/high/low/vwap/turn_fl).
    Subclasses must implement ``process`` and ``block_loaders``.
    """
    def final_feat(self) -> list[str]:
        """Return the standard OHLCV feature list."""
        return [*TRADE_FEAT]

    @staticmethod
    def allocate_turn_fl_by_bar_volume(
        data_block : DataBlock ,
        day_turn_fl : torch.Tensor | Any ,
        * ,
        vol_feat : str = 'volume' ,
        clip : float = TURN_FL_BAR_CLIP ,
    ) -> DataBlock:
        """
        Replace intraday ``volume`` by day ``turn_fl`` allocated by bar volume share.

        ``turn_bar = day_turn_fl * vol_bar / sum_inday(vol_bar)``, then clipped to
        ``[0, clip]`` (percent). Uses only intraday volumes for the share so
        day/minute volume unit mismatches (手 vs 股) cannot inflate turnover.
        """
        if data_block.empty or vol_feat not in data_block.feature:
            return data_block
        i_vol = int(np.where(data_block.feature == vol_feat)[0][0])
        vol = data_block.values[..., i_vol : i_vol + 1]  # (N, T, I, 1)
        if torch.is_tensor(day_turn_fl) and day_turn_fl.dtype != vol.dtype:
            day_turn_fl = day_turn_fl.to(dtype = vol.dtype)
        # shape: (N, T, 1, 1) — sum over intraday bars
        vol_sum = vol.sum(dim = 2 , keepdim = True)
        share = torch.where(
            vol_sum > 0 ,
            vol / vol_sum ,
            torch.full_like(vol , torch.nan) ,
        )
        turn = day_turn_fl * share
        turn = torch.where(torch.isfinite(turn) , turn.clamp(0.0 , clip) , turn)
        data_block.values[..., i_vol : i_vol + 1] = turn.to(dtype = data_block.values.dtype)
        return data_block.rename_feature({vol_feat : 'turn_fl'})

class MicellaneousPreProcessor(PreProcessor):
    """
    Miscellaneous preprocessor for data that does not fit into general workflow.
    """
    def process(self, blocks : dict[str,DataBlock]): 
        return DataBlock()
    def block_loaders(self , **kwargs) -> dict[str,BlockLoader]: 
        return {}
    def final_feat(self) -> list[str] | None: 
        return None

    @abstractmethod
    def pre_process(
        self , start : int | None = None , end : int | None = None , * , 
        secid : Base.alias.SecidType = None , **kwargs
    ) -> DataBlock:
        raise NotImplementedError(f'{self.__class__.__name__} does not implement pre_process')
