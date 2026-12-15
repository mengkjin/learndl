"""
DataBlock is a class that represents a block of stored data in tensor format (secid , date , inday , feature).
"""

from __future__ import annotations

import torch
import numpy as np
import pandas as pd
import polars as pl
import os

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any , Literal , TypeAlias , get_args
from collections.abc import Iterable

from src.proj import PATH , CALENDAR , Logger , Base , Load , Save , DB , Dates
from src.proj.db.basic.const import canonical_db_source
from src.proj.db.io.output_lock import output_lock
from src.shared.numeric.basic import (
    match_slice , forward_fillna , index_merge , intersect_copy , intersect_mesh_bytes ,
    intersect_pos_slice , INTERSECT_MESH_MAX_BYTES , IndexMergeMethod , IntersectCopyMethod ,
)

__all__ = ['DataBlock', 'raw_sources_only']

_raw_sources = ContextVar('datablock_raw_sources', default=False)


@contextmanager
def raw_sources_only():
    """Read current database files without loading or republishing raw block caches."""
    token = _raw_sources.set(True)
    try:
        yield
    finally:
        _raw_sources.reset(token)


def _trace(tag: str, **objects) -> None:
    if os.environ.get('LEARNDL_MEMORY_TRACE') == '1':
        from src.data.util.mem_trace import trace_stage
        trace_stage(tag, **objects)

INDAY_MARK_COLUMNS : tuple[str,...] = ('inday' , 'minute')
FREQUENT_DBS : tuple[str,...] = ('trade.day' , 'trade.day_val' , 'models.tushare_cne5_exp')
FREQUENT_MIN_DATES : int = 500

DumpSuffix : TypeAlias = Literal['.mmap' , '.pt' , '.feather']
FillNanOption : TypeAlias = Literal['guess'] | bool | None
AutoFillOption : TypeAlias = Literal['forward'] | int | float
PREFERRED_DUMP_SUFFIX : DumpSuffix = '.mmap'

_AUTOFILL_VOL_FEATURES : tuple[str , ...] = ('volume' , 'amount' , 'turn_tt' , 'turn_fl' , 'turn_fr')
_AUTOFILL_PRICE_FEATURES : tuple[str , ...] = ('preclose' , 'close' , 'high' , 'low' , 'open' , 'vwap')

def data_type_abbr(key : str) -> str:
    """
    Normalise a data-type key to its canonical short form.

    Rules
    -----
    - ``trade_<suffix>`` → ``<suffix>``
    - ``rtn_lag*`` / ``res_lag*`` / ``std_lag*`` → ``<prefix><sum_of_lags>``
    - ``'y'`` or ``'labels'`` → ``'y'``
    - all other keys → unchanged (lowercased)
    """
    key = key.lower()
    if (key.startswith('trade_') and len(key)>6):
        return key.removeprefix('trade_')
    elif key.startswith(('rtn_lag','res_lag','std_lag')):
        return '{:s}{:d}'.format(key[:3] , sum([int(s) for s in key[7:].split('_')]))
    elif key in ['y' , 'labels']:
        return 'y'
    else:
        return key

def data_type_alias(key : str) -> list[str]:
    """return possible alternatives for a key , the key itself must be the last one , so when iteration ends will use the input key"""
    alias = [f'trade_{key}' , key.replace('trade_','') , key]
    assert alias[-1] == key , f'{alias[-1]} != {key}'
    return alias

def save_dict(data : dict , file_path : Base.strPath) -> None:
    """
    Save a dictionary to disk.

    Supports ``.npz`` (numpy compressed) and ``.pt`` / ``.pth`` (torch pickle)
    formats, chosen by the file suffix.
    """
    file_path = Path(file_path)
    assert not file_path.exists() or file_path.is_file() , file_path
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    if file_path.suffix in ['.npz' , '.npy' , '.np']:
        np.savez_compressed(file_path , **data)
    elif file_path.suffix in ['.pt' , '.pth']:
        torch.save(data , file_path , pickle_protocol = 5)
    else:
        raise Exception(file_path)


def _fill_trade_cache(df: pd.DataFrame | pl.DataFrame, db_src: str, db_key: str) -> None:
    """Reuse bulk-loaded quotes in the process-local trading cache."""
    source = canonical_db_source(db_src)
    if source == 'trade' and len(df):
        from src.data.loader.data_vendor import DATAVENDOR

        DATAVENDOR.db_loads_callback(df, source, db_key)


def load_dict(file_path : Base.strPath , keys = None) -> dict[str,Any]:
    """
    Load a dictionary from disk.

    Supports ``.npz`` and ``.pt`` / ``.pth`` formats.  If ``keys`` is given,
    only those keys are returned (intersected with the file's actual keys).
    The file must exist; an ``AssertionError`` is raised otherwise.
    """
    file_path = Path(file_path)
    assert file_path.exists() and file_path.is_file() , file_path
    if file_path.suffix in ['.npz' , '.npy' , '.np']:
        file = np.load(file_path)
    elif file_path.suffix in ['.pt' , '.pth']:
        file = Load.torch(file_path)
    else:
        raise Exception(file_path)
    keys = file.keys() if keys is None else np.intersect1d(keys , list(file.keys()))
    data = {k:file[k] for k in keys}
    return data

@dataclass
class DataBlock:
    """
    Core 4-D tensor container: ``(N_secid, N_date, N_inday, N_feature)``.

    The central data structure used throughout the model pipeline.  Each axis
    has a corresponding coordinate array:

    - ``secid``   : 1-D int array of stock identifiers
    - ``date``    : 1-D int array of trading dates (yyyyMMdd)
    - ``inday``   : implicit int range ``[0, N_inday)`` (1 for daily data)
    - ``feature`` : 1-D str array of feature names

    An uninitiated block (``values is None``) is treated as empty and acts as
    a neutral element in merge operations.

    Construction
    ------------
    - ``DataBlock(values, secid, date, feature)``   , direct
    - ``DataBlock.from_pandas(df)``                 , from long-format MultiIndex DataFrame
    - ``DataBlock.from_polars(df)``                 , from Polars DataFrame
    - ``DataBlock.load_raw(db_src, db_key, ...)``   , from database with optional caching
    - ``DataBlock.load_dump(...)``                  , from pre-saved ``.mmap`` / ``.pt`` / ``.feather``

    Key operations
    --------------
    - Alignment : ``align_secid``, ``align_date``, ``align_feature``, ``align_secid_date``
    - Merging   : ``merge(block_list, ...)``  — union/intersect/stack/check per axis
    - Slicing   : ``loc``, ``subset``, ``slice_date``
    - Transforms: ``adjust_price``, ``adjust_volume``, ``ffill``, ``autofill``, ``mask_values``
    - Persistence: ``save_dump``, ``load_dump``, ``path_preprocess``
    - Normalisation: ``hist_norm``, ``load_preprocess_norms``
    """
    values  : torch.Tensor | Any = None 
    secid   : np.ndarray | Any = None 
    date    : np.ndarray | Any = None 
    feature : np.ndarray | Any = None

    def __post_init__(self) -> None:
        self.asserted()

    def uninitiate(self):
        """Reset all fields to None, producing an empty uninitiated block."""
        self.values  = None
        self.secid   = None
        self.date    = None
        self.feature = None

    def to_dict(self):
        return {
            'values' : self.values,
            'secid' : self.secid,
            'date' : self.date,
            'feature' : self.feature,
        }

    def update(self , **kwargs):
        """
        Update one or more fields in-place and re-run ``asserted()``.

        Accepted keyword arguments: ``values``, ``secid``, ``date``, ``feature``.
        Changing ``feature`` calls ``on_change_feature()`` to invalidate any
        feature-dependent cached state.
        """
        if 'values' in kwargs:
            self.values = kwargs['values']
        if 'secid' in kwargs:
            self.secid = kwargs['secid']
        if 'date' in kwargs:
            self.date = kwargs['date']
        if 'feature' in kwargs:
            if kwargs['feature'] is None or len(kwargs['feature']) == 0 or np.array_equal(self.feature , kwargs['feature']):
                pass
            else:
                self.on_change_feature()
                self.feature = kwargs['feature']
        return self.asserted()

    def asserted(self):
        """
        Validate and normalise all fields after construction or mutation.

        - Converts ``secid``, ``date``, ``feature`` to numpy arrays.
        - Ensures ``values`` is a 4-D ``torch.Tensor`` (auto-inserts inday=1 dim
          when a 3-D tensor is provided).
        - Asserts shape consistency between ``values`` and the coordinate arrays.
        """
        self.secid = Base.ensure_secid(self.secid)
        self.date = Base.ensure_date(self.date)
        self.feature = Base.ensure_feature(self.feature)

        if self.initiated:
            assert self.secid is not None and self.date is not None and self.feature is not None, \
                (self.secid, self.date, self.feature)
            l0 , l1 , l3 = self.index_lens
            if isinstance(self.values , (int , float)):
                self.values = torch.full((l0,l1,1,l3),self.values)
            elif not isinstance(self.values , torch.Tensor):
                self.values = torch.Tensor(self.values)
            if self.ndim == 3: 
                self.values = self.values.unsqueeze(2)
            assert self.ndim == 4 , self.shape
            assert self.shape[0] == l0 , (self.shape[0] , l0)
            assert self.shape[1] == l1 , (self.shape[1] , l1)
            assert self.shape[3] == l3 , (self.shape[3] , l3)
        return self
    
    def __repr__(self):
        """Return a compact one-line summary of shape and index arrays."""
        if self.initiated:
            return f'{self.__class__.__name__}(values={self.shape},secid={str(self.secid)},date={str(self.date)},feature={self.feature})'
        else:
            return f'{self.__class__.__name__}()'

    def __len__(self):
        """Number of securities (first dimension), or 0 if uninitiated."""
        return len(self.values) if self.initiated else 0

    @property
    def initiated(self):
        """True if ``values`` is not None."""
        return self.values is not None

    @property
    def shape(self):
        """Shape of ``values`` as a tuple ``(N_secid, N_date, N_inday, N_feature)``."""
        return Base.shape(self.values)

    @property
    def index_lens(self) -> tuple[int, int, int]:
        """Length of the index arrays as a tuple ``(N_secid, N_date, N_inday)``."""
        return (
            0 if self.secid is None else len(self.secid), 
            0 if self.date is None else len(self.date), 
            0 if self.feature is None else len(self.feature)
        )

    @property
    def dtype(self):
        """Torch dtype of ``values``, or None if uninitiated."""
        return None if self.values is None else self.values.dtype

    @property
    def nbytes(self) -> int:
        """Payload bytes of ``values`` plus index arrays; 0 if empty."""
        if self.empty or not isinstance(self.values , torch.Tensor):
            return 0
        n = int(self.values.numel() * self.values.element_size())
        for arr in (self.secid , self.date , self.feature):
            if arr is not None:
                n += int(np.asarray(arr).nbytes)
        return n

    @property
    def ndim(self):
        """Number of dimensions (always 4 when initiated)."""
        return None if self.values is None else self.values.ndim

    @property
    def empty(self):
        """True if uninitiated or ``values`` has zero elements."""
        return not self.initiated or Base.empty(self.values)

    @property
    def max_date(self):
        """Maximum date in the ``date`` array, or None if empty."""
        return Base.max_of_date(self.date)

    @property
    def min_date(self):
        """Minimum date in the ``date`` array, or None if empty."""
        return Base.min_of_date(self.date)

    @property
    def inday(self) -> np.ndarray:
        """Integer range ``[0, N_inday)`` representing the intra-day bar indices."""
        return np.arange(self.shape[2])

    @property
    def first_meaningful_date(self):
        """First date that has at least one finite value; returns 99991231 if none."""
        dates = self.meaningful_dates
        return dates[0] if len(dates) > 0 else 99991231

    @property
    def last_meaningful_date(self):
        """Last date that has at least one finite value; returns 19000101 if none."""
        dates = self.meaningful_dates
        return dates[-1] if len(dates) > 0 else 19000101

    @property
    def meaningful_dates(self):
        """Array of dates for which at least one finite value exists across secid/inday/feature."""
        if self.empty:
            return np.array([],dtype = int)
        with torch.no_grad():
            mask = ~(self.values.isnan().all(dim = (0,2,3)).cpu().detach().numpy())
        return self.date[mask]

    def set_flags(self , **kwargs):
        """
        Attach arbitrary metadata flags to this block (e.g. ``category``, ``db_src``).
        No-op if the block is uninitiated.  Returns ``self`` for chaining.
        """
        if not self.initiated:
            # will not set flags if the block is not initiated
            return self
        self.flags.update(kwargs)
        return self

    def check_flags(self , **kwargs):
        """Assert that the current flags match the given key=value pairs."""
        for key , value in kwargs.items():
            if self.flags[key] != value:
                raise ValueError(f'Invalid flags: {self.flags} , compare to {kwargs} try set then first before checking!')
        return self

    @cached_property
    def flags(self):
        return {}
    
    def date_within(self , start : int | None = None , end : int | None = None , interval = 1) -> np.ndarray:
        """Return the subset of ``self.date`` within ``[start, end]``, optionally strided."""
        date = self.date
        if start is not None:
            date = date[date >= start]
        if end is not None:
            date = date[date <= end]
        return date[::interval]
    
    @classmethod
    def merge(
        cls , block_list : Iterable[DataBlock] , * , inplace = False ,
        secid_method : IndexMergeMethod = 'union' ,
        date_method : IndexMergeMethod = 'union' ,
        inday_method : IndexMergeMethod = 'check' ,
        feature_method : IndexMergeMethod = 'stack' ,
        copy_method : IntersectCopyMethod = 'auto' ,
        mesh_max_bytes : int = INTERSECT_MESH_MAX_BYTES ,
    ):
        """
        Merge multiple blocks into one block.

        Copies overlapping ``(secid, date, inday, feature)`` cells via
        ``intersect_copy``. ``copy_method='auto'`` compares logical int64 grid
        volume against ``mesh_max_bytes``; negative thresholds force broadcast.
        This estimate is not physical storage or peak RSS. If ``inplace`` is
        True, merge into the first block.
        """
        blocks = [*block_list]
        if inplace:
            assert blocks , 'merge: inplace is True, but block_list is empty'
            target_block = blocks[0]
        else:
            target_block = cls()
        merge_blocks = [blk for blk in blocks if isinstance(blk , cls) and not blk.empty]
        if not merge_blocks or (len(merge_blocks) == 1 and (merge_blocks[0] is target_block)):
            return target_block
        elif target_block.empty and len(merge_blocks) == 1:
            target_block.update(**merge_blocks[0].to_dict())
            return target_block

        secid   = index_merge([blk.secid   for blk in merge_blocks] , method = secid_method)
        date    = index_merge([blk.date    for blk in merge_blocks] , method = date_method)
        inday   = index_merge([blk.inday   for blk in merge_blocks] , method = inday_method)
        feature = index_merge([blk.feature for blk in merge_blocks] , method = feature_method)

        proto = merge_blocks[0].values
        _trace('merge before-allocation', sources=merge_blocks)
        values = torch.full(
            (len(secid) , len(date) , len(inday) , len(feature)) ,
            torch.nan ,
            dtype = proto.dtype ,
            device = proto.device ,
        )
        dst_axes = [secid , date , inday , feature]
        _trace('merge allocated', destination=values)
        method = copy_method
        if method == 'auto':
            mesh_peak = max(
                intersect_mesh_bytes(dst_axes , [blk.secid , blk.date , blk.inday , blk.feature])
                for blk in merge_blocks
            )
            method = 'mesh' if mesh_peak <= mesh_max_bytes else 'broadcast'
        for blk in merge_blocks:
            _trace(f'merge before-copy {method}', source=blk, destination=values)
            intersect_copy(
                values , dst_axes , blk.values , [blk.secid , blk.date , blk.inday , blk.feature] ,
                method = method , mesh_max_bytes = mesh_max_bytes ,
            )
            _trace(f'merge after-copy {method}', destination=values)

        target_block.update(values = values , secid = secid , date = date , feature = feature)
        return target_block

    def merge_others(self , *others : DataBlock , inplace = False):
        """Merge one or more additional blocks into this block; equivalent to ``merge([self, *others])``."""
        merge_blocks = [blk for blk in others if blk is not self and not blk.empty]
        if not merge_blocks:
            return self
        self = self.merge([self , *merge_blocks] , inplace = inplace)
        self = self.align_feature(self.feature , inplace = True)
        return self
    
    def to(self , *args , **kwargs):
        """Cast ``values`` to a different dtype or device (forwarded to ``torch.Tensor.to``)."""
        if not self.initiated:
            return self
        self.values = self.values.to(*args , **kwargs)
        return self
    
    def copy(self):
        """Return a deep copy of this block."""
        return deepcopy(self)

    def align(
        self , secid : Base.alias.SecidType = None , date : Base.alias.DateType = None , 
        feature : Base.alias.NamesType = None , inplace = False
    ) -> DataBlock:
        """Convenience wrapper: align secid+date then feature in one call."""
        if not self.initiated:
            return self
        blk = self.align_secid_date(secid , date , inplace = inplace)
        blk = blk.align_feature(feature , inplace = True)
        return blk

    def subset(
        self , secid : Base.alias.SecidType = None , date : Base.alias.DateType = None , 
        feature : Base.alias.NamesType = None , inday : Base.intNums | None = None , 
        fillna : Any = None
    ) -> DataBlock:
        """
        Return a new DataBlock containing only the requested index slices.

        Unlike ``align_*`` methods, ``subset`` always returns a new block
        (never in-place) and does not fill missing positions with NaN.
        """
        if not self.initiated:  
            return self
        values  = self.loc(secid , date , feature , inday , fillna)
        secid = self.secid if secid is None else secid
        date = self.date if date is None else date
        feature = self.feature if feature is None else feature
        return self.__class__(values , secid , date , feature)

    def align_secid(self , secid : Base.alias.SecidType = None , inplace = False) -> DataBlock:
        """
        Re-index the security axis to ``secid``.

        Missing secids are filled with NaN; extra secids in the current block
        are dropped.  If ``secid`` is a sub-set of ``self.secid``, a fast
        index-lookup path is used instead of creating a new full tensor.
        """
        if not self.initiated:
            return self
        secid = Base.ensure_secid(secid)
        if not inplace:
            self = self.copy()
        if secid is None or len(secid) == 0 or np.array_equal(secid , self.secid): 
            return self
        elif np.isin(secid , self.secid).all():
            return self.update(values = self.loc(secid = secid) , secid = secid)
        values = torch.full((len(secid) , *self.shape[1:]) , np.nan).to(self.values)
        tar_pos , src_pos = intersect_pos_slice(secid , self.secid)
        values[tar_pos] = self.values[src_pos]
        return self.update(values = values , secid = secid)
       
    def align_date(self , date : Base.alias.DateType = None , inplace = False) -> DataBlock:
        """
        Re-index the date axis to ``date``.

        Missing dates are filled with NaN; extra dates in the current block
        are dropped.  Same fast-path optimisation as ``align_secid``.
        """
        if not self.initiated:
            return self
        date = Base.ensure_date(date)
        if not inplace:
            self = self.copy()
        if date is None or len(date) == 0 or np.array_equal(date , self.date): 
            return self
        elif np.isin(date , self.date).all():
            return self.update(values = self.loc(date = date) , date = date)
        values = torch.full((self.shape[0] , len(date) , *self.shape[2:]) , np.nan).to(self.values)
        tar_pos , src_pos = intersect_pos_slice(date , self.date)
        values[:,tar_pos] = self.values[:,src_pos]
        return self.update(values = values , date = date)

    def slice_date(self , start : int | None = None , end : int | None = None):
        """Restrict the date axis to [start, end] without creating NaN-padded rows."""
        if not self.initiated:
            return self
        start = start or self.date[0]
        end = end or self.date[-1]
        if start > self.date[0] or end < self.date[-1]:
            return self.align_date(self.date_within(start , end) , inplace = True)
        else:
            return self
    
    def align_secid_date(
        self , secid : Base.alias.SecidType = None , date : Base.alias.DateType = None , 
        inplace = False
    ) -> DataBlock:
        """
        Jointly re-index both secid and date axes in a single tensor allocation.

        Faster than chaining ``align_secid`` + ``align_date`` when both axes
        need to change, because it avoids an intermediate tensor.
        """
        # to speed up than .align_secid(secid = secid).align_date(date = date)
        if not self.initiated:
            return self
        secid = Base.ensure_secid(secid)
        date = Base.ensure_date(date)
        if not inplace:
            self = self.copy()
        if (secid is None or len(secid) == 0) and (date is None or len(date) == 0): 
            return self
        elif secid is None or len(secid) == 0 or np.array_equal(secid , self.secid):
            return self.align_date(date = date, inplace = True)
        elif date is None or len(date) == 0 or np.array_equal(date , self.date):
            return self.align_secid(secid = secid, inplace = True)
        elif np.isin(secid , self.secid).all() or np.isin(date , self.date).all():
            return self.align_date(date = date, inplace = True).align_secid(secid = secid, inplace = True)
        else:
            values = torch.full((len(secid),len(date),*self.shape[2:]) , np.nan).to(self.values)
            intersect_copy(values , [secid , date] , self.values , [self.secid , self.date])
            return self.update(values = values , secid = secid , date = date)
    
    def align_feature(
        self , feature : Base.alias.NamesType = None , inplace = False
    ) -> DataBlock:
        """
        Re-index the feature axis to ``feature``.

        Missing features are filled with NaN; extra features in the current
        block are dropped.  Calls ``on_change_feature()`` when the feature
        set changes.
        """
        if not self.initiated:
            return self
        feature = Base.ensure_feature(feature) 
        if not inplace:
            self = self.copy()
        if feature is None or len(feature) == 0 or np.array_equal(feature , self.feature): 
            return self
        if np.isin(feature , self.feature).all():
            return self.update(values = self.loc(feature = feature) , feature = feature)
        values = torch.full((*self.shape[:-1],len(feature)) , np.nan).to(self.values)
        tar_pos , src_pos = intersect_pos_slice(feature , self.feature)
        values[...,tar_pos] = self.values[...,src_pos]
        self = self.update(values = values , feature = feature)
        self.on_change_feature()
        return self
        
    def add_feature(self , new_feature : str , new_value : np.ndarray | torch.Tensor) -> DataBlock:
        """Append a new feature column (and its values) to the block in-place."""
        if not self.initiated:
            return self
        assert new_value.shape == self.shape[:-1] , (new_value.shape , self.shape[:-1])
        new_value = new_value.reshape(*new_value.shape , 1)
        self.values  = torch.concatenate([self.values,torch.Tensor(new_value)],dim=-1)
        self.feature = np.concatenate([self.feature,[new_feature]],axis=0)
        self.on_change_feature()
        return self
    
    def rename_feature(self , rename_dict : dict) -> DataBlock:
        """Rename features according to ``rename_dict`` (old_name → new_name)."""
        if not self.initiated or len(rename_dict) == 0: 
            return self
        feature = self.feature.astype(object)
        for k,v in rename_dict.items(): 
            feature[feature == k] = v
        self.feature = feature.astype(str)
        self.on_change_feature()
        return self
    
    def loc(
        self , secid : Base.alias.SecidType = None , date : Base.alias.DateType = None , 
        feature : Base.alias.NamesType = None , inday : Base.intNums | None = None , fillna : Any = None
    ) -> torch.Tensor | Any:
        """
        Extract a sub-tensor by positional index matching (not alignment).

        Only elements present in the given index arrays are returned; the
        output shape reflects the intersection sizes, not the requested sizes.
        ``fillna`` replaces NaN in the output when provided.
        """
        values = self.values
        if values is None:
            return values

        if feature is not None: 
            values = values[...,match_slice(feature , self.feature)]

        if inday is not None: 
            values = values[:,:,match_slice(inday , self.inday)]

        if date is not None: 
            values = values[:,match_slice(date , self.date)]

        if secid is not None: 
            values = values[match_slice(secid , self.secid)]

        if fillna is not None: 
            values = values.nan_to_num(fillna)
        return values

    @classmethod
    def concat_feature(cls , block_list : list[DataBlock]) -> DataBlock:
        """
        Concatenate blocks along the feature axis.

        All blocks must share identical ``secid`` and ``date`` arrays.
        Returns a new block with features from all input blocks stacked in order.
        """
        blocks = [blk for blk in block_list if isinstance(blk , cls) and blk.initiated] 
        _trace('concat-feature before-copy', sources=blocks)
        new_blk = DataBlock()
        for i , blk in enumerate(blocks): 
            if i == 0:
                new_blk = blk.copy()
            else:
                assert np.array_equal(new_blk.secid , blk.secid) , (new_blk.secid , blk.secid)
                assert np.array_equal(new_blk.date , blk.date) , (new_blk.date , blk.date)
                new_blk.feature = np.concatenate([new_blk.feature , blk.feature])
                new_blk.values  = torch.concatenate([new_blk.values  , blk.values] , dim=-1)
        new_blk.on_change_feature()
        _trace('concat-feature done', result=new_blk)
        return new_blk

    @classmethod
    def from_polars(cls , df : pl.DataFrame | None) -> DataBlock:
        """convert polars dataframe to DataBlock"""
        if df is None or df.is_empty(): 
            return cls()

        _trace(f'from-polars input rows={df.height}', df=df)

        # 1. Define the unique keys (keep these eager for the shape)
        assert 'secid' in df.columns and 'date' in df.columns , f'{df.columns} must contain secid and date'
        inday_marks = [inday_mark for inday_mark in INDAY_MARK_COLUMNS if inday_mark in df.columns]
        assert len(inday_marks) <= 1 , f'{df.columns} must contain less than one of {INDAY_MARK_COLUMNS}'
        secid = df['secid'].unique().sort()
        date  = df['date'].unique().sort()
        if inday_marks:
            if inday_marks[0] != 'inday':
                df = df.with_columns(pl.col(inday_marks[0]).cast(pl.Int64).alias('inday'))
            inday = df['inday'].unique().sort()
        else:
            df = df.with_columns(pl.lit(0).alias('inday'))
            inday = pl.Series('inday', [0])
        feature = [c for c in df.columns if c not in ['secid','date','inday']]

        # 2. Use the Lazy API for the heavy lifting
        # This creates a "Plan" that Polars will optimize before running
        grid_lazy = secid.to_frame().join(date.to_frame(), how="cross").join(inday.to_frame(), how="cross").lazy()
        _trace(f'from-polars before-join N={secid.len()} T={date.len()} I={inday.len()} F={len(feature)}', df=df)
        values = (
            grid_lazy
            .join(df.lazy(), on=['secid', 'date' , 'inday'], how="left")
            .sort(['secid', 'date' , 'inday']) 
            .select(feature)
            .collect()
        )
        _trace('from-polars joined', dense=values)
        values = values.to_numpy()
        _trace('from-polars numpy', array=values)
        values = torch.from_numpy(values)
        try:
            values = values.reshape(secid.len(), date.len(), inday.len(), len(feature))
        except RuntimeError as exc:
            # Only pay for duplicate checks when the dense grid cannot be reshaped.
            keys = ['secid', 'date', 'inday']
            duplicates = df.filter(df.select(keys).is_duplicated())
            if duplicates.is_empty():
                raise
            duplicate_dates = duplicates['date'].unique().sort().to_list()
            Logger.warning(f'DataBlock.from_polars: duplicate stock/date/inday rows; '
                           f'dates: {duplicate_dates}. Removing identical rows before retrying.')
            unique = df.unique(maintain_order=True)
            conflicts = unique.filter(unique.select(keys).is_duplicated())
            if not conflicts.is_empty():
                conflict_dates = conflicts['date'].unique().sort().to_list()
                examples = conflicts.select(keys).unique().sort(keys).head(5).to_dicts()
                raise ValueError(f'DataBlock.from_polars: conflicting values for the same stock/date/inday; '
                                 f'dates: {conflict_dates}; examples: {examples}') from exc
            del values
            values = torch.from_numpy(
                grid_lazy.join(unique.lazy(), on=keys, how='left').sort(keys)
                .select(feature).collect().to_numpy()
            ).reshape(secid.len(), date.len(), inday.len(), len(feature))
        _trace('from-polars tensor', tensor=values)
        block = cls(values , secid.to_numpy() , date.to_numpy() , feature)
        return block

    
    @classmethod
    def from_pandas(cls , df : pd.DataFrame | None) -> DataBlock:
        """convert pandas dataframe to DataBlock"""
        if df is None or df.empty: 
            return cls()
        try:
            import xarray as xr
            from src.data.containers.nd import NdData
            df = df.reset_index().drop(columns = ['index'] , errors = 'ignore').set_index(['secid' , 'date'])
            inday_marks = [inday_mark for inday_mark in INDAY_MARK_COLUMNS if inday_mark in df.columns]
            assert len(inday_marks) <= 1 , f'{df.columns} must contain less than one of {INDAY_MARK_COLUMNS}'
            if inday_marks:
                df = df.rename(columns = {inday_marks[0]:'inday'}).set_index('inday' , append = True)
            xarr = NdData.from_xarray(xr.Dataset.from_dataframe(df))
        except Exception as e:
            Logger.error(f'Failed to convert DataFrame to NdData: {e}')
            Logger.print_exc(e)
            Logger.display(df[df.index.duplicated()] , title = 'Duplicate index in DataFrame')
            raise
        try:
            block = cls(xarr.values , xarr.index[0] , xarr.index[1] , xarr.index[-1])
        except Exception:
            import src
            setattr(src , 'xarr' , xarr)
            Logger.stdout(xarr)
            raise
        return block

    def to_dataframe(
        self , drop_inday = True , start : int | None = None , end : int | None = None
    ) -> pd.DataFrame:
        """
        Convert the block to a long-format pandas DataFrame.

        Index is ``MultiIndex [secid, date]`` (or ``[secid, date, inday]`` when
        ``drop_inday=False`` and N_inday > 1).  Columns match ``self.feature``.
        Optionally restricts to dates in ``[start, end]``.
        """
        if start is not None or end is not None:
            date_slice = np.repeat(True,len(self.date))
            if start is not None: 
                date_slice[self.date < start] = False
            if end   is not None: 
                date_slice[self.date > end]   = False
            values = self.values[:,date_slice]
            date = self.date[date_slice]
        else:
            values = self.values
            date = self.date
        if drop_inday and values.shape[2] == 1:
            df_index = pd.MultiIndex.from_product([self.secid.tolist() , date.tolist()] , names = ['secid' , 'date'])
        else:
            df_index = pd.MultiIndex.from_product([self.secid.tolist() , date.tolist() , self.inday.tolist()] , names = ['secid' , 'date' , 'inday'])
        df = pd.DataFrame(values.flatten(end_dim=-2).cpu().numpy() , index = df_index , columns = self.feature)
        return df


    @cached_property
    def price_adjusted(self) -> bool: 
        """Return flag of if the price is adjusted by adjfactor"""
        return False

    @cached_property
    def volume_adjusted(self) -> bool: 
        """Return flag of if the volume is adjusted by adjfactor"""
        return False

    @staticmethod
    def data_type_abbr(key : str) -> str: 
        """Return the abbreviation of the data type"""
        return data_type_abbr(key)

    @staticmethod
    def data_type_alias(key : str) -> list[str]: 
        """Return the alias of the data type"""
        return data_type_alias(key)

    @classmethod
    def last_preprocess_date(cls , key , frame : Base.lit.DataBlockTimeFrame) -> int | None:
        """
        Return the calendar date (yyyyMMdd int) when the preprocess dump was last written. 
        Use min instead of max to make sure the earliest one, on which skip update is limited.
        """
        path = cls.path_preprocess(key , frame)
        if path.suffix == '.mmap':
            dates = [PATH.file_modified_date(sub_path) for sub_path in path.rglob('*')] if path.exists() else []
            return min(dates) if dates else None
        else:
            return PATH.file_modified_date(cls.path_preprocess(key , frame))
    
    @classmethod
    def last_preprocess_time(cls , key , frame : Base.lit.DataBlockTimeFrame) -> int | None:
        """
        Return the wall-clock timestamp (datetime) when the preprocess dump was last written.
        Use min instead of max to make sure the earliest one, on which skip update is limited.
        """
        path = cls.path_preprocess(key , frame)
        if path.suffix == '.mmap':
            times = [PATH.file_modified_time(sub_path) for sub_path in path.rglob('*')] if path.exists() else []
            return min(times) if times else None
        else:
            return PATH.file_modified_time(path)

    @classmethod
    def min_data_date(cls , key : str , frame : Base.lit.DataBlockTimeFrame) -> int | None:
        """Return the minimum date stored in the preprocess dump for ``key`` / ``type``."""
        try:
            path = cls.path_preprocess(key , frame)
            if not path.exists():
                return None
            if path.suffix == '.mmap':
                return min(Load.mmap(path , values=False , index=True)['index']['date'])
            elif path.suffix == '.pt':
                return min(load_dict(path)['date'])
            elif path.suffix == '.feather':
                return pl.read_ipc(path).select('date').min().item()
            else:
                raise ValueError(f'Unsupported suffix: {path.suffix}')
        except ModuleNotFoundError as e:
            Logger.error(f'min_data_date({key , frame}) error: ModuleNotFoundError: {e}')
            return None

    @classmethod
    def max_data_date(cls , key : str , frame : Base.lit.DataBlockTimeFrame) -> int | None:
        """Return the maximum date stored in the preprocess dump for ``key`` / ``type``."""
        try:
            path = cls.path_preprocess(key , frame)
            if not path.exists():
                return None
            if path.suffix == '.mmap':
                return max(Load.mmap(path , values=False , index=True)['index']['date'])
            elif path.suffix == '.pt':
                return max(load_dict(path)['date'])
            elif path.suffix == '.feather':
                return pl.read_ipc(path).select('date').max().item()
            else:
                raise ValueError(f'Unsupported suffix: {path.suffix}')
        except ModuleNotFoundError as e:
            Logger.error(f'max_data_date({key , frame}) error: ModuleNotFoundError: {e}')
            return None

    def ffill(self , if_fill : bool = True , * , stretch : bool = True) -> DataBlock:
        """
        Forward-fill NaN values along chronological time. No-op when ``if_fill=False``.

        Args:
            if_fill: When False, return unchanged.
            stretch: When True (default) and ``N_inday > 1``, treat ``(date, inday)``
                as a folded time series: fill on ``(N, T*I, F)`` then restore
                ``(N, T, I, F)``. When False, always fill on date axis (axis=1)
                per inday slot — required for synthetic packs such as ``week``
                where inday holds overlapping calendar days rather than true
                intraday bars.
        """
        if self.empty:
            return self
        if if_fill:
            self._forward_fillna_time(self.values , stretch = stretch)
        return self

    def fillna(self , value : Any = 0) -> DataBlock:
        """Replace all NaN values in ``values`` with the given scalar."""
        if self.empty:
            return self
        _trace('fillna before', block=self)
        self.values = self.values.nan_to_num(value)
        _trace('fillna after', block=self)
        return self

    def autofill(
        self ,
        vol_feat : AutoFillOption = 0 ,
        vol_price : AutoFillOption = 'forward' ,
        vol_other : AutoFillOption = 'forward' ,
        * ,
        stretch : bool = True ,
    ) -> DataBlock:
        """
        Feature-aware NaN fill along chronological time.

        Features are split into three groups with independent fill strategies:

        - volume-like (``volume`` / ``amount`` / ``turn_*``): ``vol_feat``
        - price-like (OHLC / ``vwap`` / ``preclose``): ``vol_price``
        - remaining features: ``vol_other``

        Each strategy may be ``'forward'`` (last-observation-carried-forward) or
        a numeric scalar (fill NaNs in the active span with that value, same as
        ``forward_fillna(..., force_value=...)``).

        ``stretch`` matches :meth:`ffill`: default stretches ``date × inday``;
        set False for axis=1-only fill (e.g. ``week`` packs).
        """
        if self.empty:
            return self
        self.autofill_values(
            self.values , self.feature , vol_feat , vol_price , vol_other , stretch = stretch ,
        )
        return self

    @classmethod
    def autofill_values(
        cls ,
        values : Any ,
        feature : np.ndarray | list[str] | tuple[str , ...] ,
        vol_feat : AutoFillOption = 0 ,
        vol_price : AutoFillOption = 'forward' ,
        vol_other : AutoFillOption = 'forward' ,
        * ,
        stretch : bool = True ,
    ) -> Any:
        """
        In-place feature-aware autofill on a values tensor/array.

        Same grouping rules as ``autofill``; does not require a ``DataBlock``
        instance so callers can fill clones without mutating cached blocks.
        """
        feat = np.asarray(feature)
        is_vol = np.isin(feat , _AUTOFILL_VOL_FEATURES)
        is_price = np.isin(feat , _AUTOFILL_PRICE_FEATURES)
        is_other = ~(is_vol | is_price)
        groups = (
            (is_vol , vol_feat) ,
            (is_price , vol_price) ,
            (is_other , vol_other) ,
        )
        active = [(mask , strategy) for mask , strategy in groups if mask.any()]
        if not active:
            return values
        first = active[0][1]
        if len(active) == 1 or all(strategy == first for _ , strategy in active[1:]):
            cls._apply_autofill(values , first , stretch = stretch)
            return values
        for mask , strategy in active:
            idx = np.where(mask)[0]
            sub = values[..., idx]
            cls._apply_autofill(sub , strategy , stretch = stretch)
            values[..., idx] = sub
        return values

    @staticmethod
    def _forward_fillna_time(
        values : Any , * , force_value : Any = None , stretch : bool = True ,
    ) -> None:
        """
        In-place LOCF (or ``force_value`` span fill) along chronological time.

        ``values`` must be 4-D ``(N_secid, N_date, N_inday, N_feature)``.

        - ``stretch=False`` or ``N_inday == 1``: ``forward_fillna`` on date axis
          (axis=1) independently per inday slot.
        - ``stretch=True`` and ``N_inday > 1``: reshape to ``(N, T*I, F)``, fill
          along axis=1, restore ``(N, T, I, F)`` so carry propagates across
          intraday bars in true time order.
        """
        if values.ndim != 4:
            raise ValueError(f'Expected 4-D values (N,T,I,F), got shape={tuple(values.shape)}')
        n_secid , n_date , n_inday , n_feat = values.shape
        if (not stretch) or n_inday == 1:
            forward_fillna(values , axis = 1 , force_value = force_value , inplace = True)
            return
        # shape: (N, T, I, F) -> (N, T*I, F) chronological stretch
        flat = values.reshape(n_secid , n_date * n_inday , n_feat)
        filled = forward_fillna(flat , axis = 1 , force_value = force_value , inplace = True)
        # Write back when reshape/fill did not alias the original storage
        # (e.g. non-contiguous feature slice that forced a copy).
        if isinstance(values , torch.Tensor):
            if filled.data_ptr() != values.data_ptr():
                values.copy_(filled.reshape(n_secid , n_date , n_inday , n_feat))
        else:
            restored = np.asarray(filled).reshape(n_secid , n_date , n_inday , n_feat)
            if not np.shares_memory(restored , values):
                values[:] = restored

    @staticmethod
    def _apply_autofill(
        values : Any , strategy : AutoFillOption | str , * , stretch : bool = True ,
    ) -> None:
        """Apply one autofill strategy in-place along chronological time."""
        if strategy == 'forward':
            DataBlock._forward_fillna_time(values , stretch = stretch)
        elif isinstance(strategy , (int , float)) and not isinstance(strategy , bool):
            DataBlock._forward_fillna_time(values , force_value = strategy , stretch = stretch)
        else:
            raise TypeError(f'Invalid autofill strategy: {strategy!r}')

    @staticmethod
    def guess_fillna(
        name : str , fillna : FillNanOption = 'guess' ,
        excl : tuple[str,...] = ('y','day','15m','min','30m','60m','week'
    )) -> bool:
        """
        Decide whether a given block should be forward-filled.

        When ``fillna='guess'``, returns True for any block whose key does
        *not* start with the excluded prefixes (i.e. factor blocks are
        filled, while return/OHLCV blocks are left raw).
        """
        if fillna == 'guess':
            return name.startswith(excl) == 0
        else:
            return bool(fillna)

    def on_change_feature(self) -> DataBlock:
        """
        Hook called whenever the feature axis is modified.

        Clears the ``'raw'`` category flag so that a block whose features
        have been transformed is not accidentally re-saved as raw data.
        """
        if self.flags.get('category') == 'raw':
            self.flags.clear()
        return self

    def adjust_price(
        self , adjfactor = True , multiply : Any = 1 , divide : Any = 1 ,
        price_feat : Base.alias.NamesType = _AUTOFILL_PRICE_FEATURES , ffill = False
    ) -> DataBlock:
        """
        Apply price adjustment factors to OHLCV price columns.

        If ``adjfactor=True`` and an ``adjfactor`` feature is present, prices are
        multiplied by it.  Optional scalar ``multiply`` and ``divide`` factors are
        applied afterwards.  Sets ``price_adjusted=True`` to prevent double-adjustment.
        NaN vwap values are back-filled from the close (or nearest available price).
        """
        if self.price_adjusted or self.empty: 
            return self
        adjfactor = adjfactor and ('adjfactor' in self.feature)
        if multiply is None and divide is None and (not adjfactor) and not ffill: 
            return self  

        price_feat = Base.ensure_name_list(price_feat , [])
        i_price = np.where(np.isin(self.feature , price_feat))[0].astype(int)
        if len(i_price) == 0: 
            return self
        v_price = self.values[...,i_price]

        if adjfactor :  
            v_price *= self.loc(feature=['adjfactor'] , fillna = 1)
        if multiply  is not None: 
            v_price *= multiply
        if divide    is not None: 
            v_price /= divide
        if ffill:
            self._forward_fillna_time(v_price)
        self.values[...,i_price] = v_price 

        if 'vwap' in self.feature:
            i_vp = np.where(self.feature == 'vwap')[0].astype(int)
            nan_idx = self.values[...,i_vp].isnan() if isinstance(self.values , torch.Tensor) else np.isnan(self.values[...,i_vp])
            nan_idx = nan_idx.squeeze(-1)
            pcols = [col for col in ['close', 'high', 'low', 'open' , 'preclose'] if col in self.feature]
            if pcols: 
                i_cp = np.where(self.feature == pcols[0])[0].astype(int)
                self.values[nan_idx , i_vp] = self.values[nan_idx , i_cp]
            else:
                ...
        
        self.price_adjusted = True
        return self
    
    def adjust_volume(
        self , multiply = None , divide = None ,
        vol_feat : Base.alias.NamesType = _AUTOFILL_VOL_FEATURES , ffill = False
    ) -> DataBlock:
        """
        Scale volume/amount/turnover columns by optional multiply/divide factors.

        Sets ``volume_adjusted=True`` to prevent double-adjustment.
        No-op if both ``multiply`` and ``divide`` are None.
        """
        if self.volume_adjusted or self.empty: 
            return self
        if multiply is None and divide is None and not ffill: 
            return self

        vol_feat = Base.ensure_name_list(vol_feat , [])
        i_vol = np.where(np.isin(self.feature , vol_feat))[0]
        if len(i_vol) == 0: 
            return self
        v_vol = self.values[...,i_vol]
        if multiply is not None: 
            v_vol *= multiply
        if divide   is not None: 
            v_vol /= divide
        if ffill:
            self._forward_fillna_time(v_vol , force_value = 0)
        self.values[...,i_vol] = v_vol
        self.volume_adjusted = True
        return self
    
    def mask_values(self , mask : dict , **kwargs) -> DataBlock:
        """
        Zero out (set to NaN) values according to mask rules.

        Currently supports ``mask = {'list_dt': N_days}`` which blanks out
        values for dates before each stock's listing date plus an offset.
        Additional mask types can be added as keys in the ``mask`` dict.
        """
        if not mask or self.empty: 
            return self
        _trace('mask before', block=self)
        mask_pos = torch.full_like(self.values , fill_value=False , dtype=torch.bool)
        if mask_list_dt := mask.get('list_dt'):
            from src.data.util.stock_info import INFO
            desc = INFO.get_desc(set_index=False)
            desc = desc[desc['secid'] > 0].loc[:,['secid','list_dt','delist_dt']]
            if len(np.setdiff1d(self.secid , desc['secid'])) > 0:
                add_df = pd.DataFrame({
                        'secid':np.setdiff1d(self.secid , desc['secid']) ,
                        'list_dt':21991231 , 'delist_dt':21991231})
                desc = pd.concat([desc,add_df],axis=0).reset_index(drop=True)

            desc = desc.sort_values('list_dt',ascending=False).drop_duplicates(subset=['secid'],keep='first').set_index('secid') 
            secid , date = self.secid , self.date
            
            list_dt = np.array(desc.loc[secid , 'list_dt'])
            list_dt[list_dt < 0] = 21991231
            list_dt = CALENDAR.offset(list_dt , offset = mask_list_dt , type = 'cd')

            delist_dt = np.array(desc.loc[secid , 'delist_dt'])
            delist_dt[delist_dt < 0] = 21991231

            tmp = torch.from_numpy(np.stack([(date <= lst) + (date >= dls) for lst,dls in zip(list_dt , delist_dt)] , axis = 0))
            mask_pos[tmp] = True

        assert (~mask_pos).sum() > 0 , 'all values are masked'
        self.values[mask_pos] = torch.nan
        _trace('mask after', block=self, mask=mask_pos)
        return self

    def extend_to(
        self , db_src : str , db_key : str , start : int | None = None , end : int | None = None , * ,
        dates : Base.alias.DateType = None , feature : Base.alias.NamesType = None , use_alt = True , inplace = True , vb_level : Base.lit.VerbosityLevel = 'max'
    ) -> DataBlock:
        """
        Extend this block by loading missing dates from the database.

        Only dates in ``dates`` (or ``start``–``end``) that are absent from
        ``self.date`` are fetched.  Price/volume adjustment flags are forwarded
        to the newly loaded block before merging.
        """
        dates = Dates(dates , start , end)
        block = self.load_raw(db_src , db_key , dates = dates - self.date , feature = feature , use_alt = use_alt , vb_level = vb_level)
        if self.price_adjusted:
            block = block.adjust_price()
        if self.volume_adjusted:
            block = block.adjust_volume()
        self = self.merge_others(block , inplace = inplace)
        return self

    @classmethod
    def path_preprocess(
        cls , key : str , frame : Base.lit.DataBlockTimeFrame , * ,
        dump_suffix : DumpSuffix = PREFERRED_DUMP_SUFFIX , find_if_not_exists = True
    ) -> Path:
        """
        Return the filesystem path for the preprocessed dump of ``key`` / ``type``.

        ``y`` uses Y; ``y_*`` uses Y_* with read fallback to legacy X_y_*.
        ``find_if_not_exists=False`` returns the canonical label path directly.
        Falls back to the first existing suffix in ``DumpSuffix``
        when ``find_if_not_exists=True`` and the canonical path does not exist.
        """
        assert key , 'key is required'
        if key.lower() in ['y' , 'labels']: 
            path = PATH.datablock.joinpath(frame , f'Y{dump_suffix}')
        elif key.lower().startswith('y_'):
            key = key.lower()
            path = PATH.datablock.joinpath(frame, f'Y_{key[2:]}{dump_suffix}')
            if not find_if_not_exists:
                return path
            # Prefer every supported canonical format over legacy X_y_* dumps.
            canonical = cls.find_existing_dump_path(path)
            if canonical.exists():
                return canonical
            legacy = cls.find_existing_dump_path(path.with_name(f'X_{key}{dump_suffix}'))
            return legacy if legacy.exists() else path
        else:
            alias_list = data_type_alias(key)
            path = None
            for new_key in alias_list:
                path = PATH.datablock.joinpath(frame , f'X_{new_key}{dump_suffix}')
                if path.exists(): 
                    break
            assert path , f'path not found for {key}'
        if find_if_not_exists:
            return cls.find_existing_dump_path(path)
        return path

    @classmethod
    @contextmanager
    def preprocess_lock(cls, key, frame):
        """Protect one block and its fit norm, including recovery after an interrupted rename."""
        canonical = cls.path_preprocess(key, frame, find_if_not_exists=False)
        with output_lock(canonical.parent / f'{cls.data_type_abbr(key)}.preprocess'):
            candidates = {canonical}
            if canonical.name.startswith('X_'):
                candidates.update(canonical.with_name(f'X_{alias}.mmap') for alias in cls.data_type_alias(key))
            for path in candidates:
                backup = path.with_name(f'{path.name}.old')
                if backup.is_dir() and not path.exists():
                    backup.rename(path)
            yield

    @classmethod
    def preprocess_dates(cls, key, frame):
        """Read the date index without loading mmap values."""
        path = cls.path_preprocess(key, frame)
        if not path.exists():
            return np.array([], dtype=int)
        if path.suffix == '.mmap':
            return np.asarray(Load.mmap(path, values=False, index=True)['index']['date'])
        if path.suffix == '.feather':
            return pl.read_ipc(path, columns=['date']).get_column('date').unique().to_numpy()
        return np.asarray(load_dict(path)['date'])

    @classmethod
    def path_raw(
        cls , src : str , key : str , * , 
        dump_suffix : DumpSuffix = PREFERRED_DUMP_SUFFIX , find_if_not_exists = True
    ) -> Path:
        """Return the path to the raw data for ``src`` / ``key``."""
        src = canonical_db_source(src)
        raw_path = PATH.datablock.joinpath('raw' , f'{src}.{key}{dump_suffix}')
        if find_if_not_exists:
            return cls.find_existing_dump_path(raw_path)
        return raw_path

    @classmethod
    def find_existing_dump_path(cls , raw_path : Path) -> Path:
        """Find the existing dump path for the raw data"""
        if raw_path.exists():
            return raw_path
        for suffix in get_args(DumpSuffix):
            new_path = raw_path.with_suffix(suffix)
            if new_path.exists():
                return new_path
        return raw_path

    @classmethod
    def load_preprocess(cls , key : str , frame : Base.lit.DataBlockTimeFrame , **kwargs) -> DataBlock:
        """Load a preprocessed block; for ``frame='predict'`` extends the date range to update_to."""
        block = cls.load_dump(category = 'preprocess' , frame = frame , preprocess_key = key)
        if frame == 'predict' and key == 'y' and not block.empty:
            block = block.align_date(CALENDAR.range(min(block.date) , CALENDAR.updated() , 'td'))
        return block

    @classmethod
    def blocks_align(
        cls , blocks : dict[str,DataBlock] , * , 
        secid = None , date = None , start = None , end = None ,
        intersect_secid = True , inplace : bool = True , vb_level : Base.lit.VerbosityLevel = 2
    ) -> dict[str,DataBlock]:
        """
        Align a dict of blocks to a common (secid, date) grid.

        secid: intersection of all blocks (when ``intersect_secid=True``).
        date : union of all blocks, clipped to ``[start, end]`` and trimmed
               so no block starts before its own first available date.
        All operations are in-place by default.
        """
        if len(blocks) <= 1:
            for key , blk in blocks.items():
                blocks[key] = blk.align_secid_date(secid , date , inplace = inplace)
            return blocks
        
        if secid is not None:
            newsecid = secid
        elif intersect_secid:  
            newsecid = index_merge([blk.secid for blk in blocks.values()] , method = 'intersect')
        else:
            newsecid = None
        
        if date is not None:
            newdate = date
        else:
            newdate = index_merge([blk.date for blk in blocks.values()] , method = 'union' , min_value = start , max_value = end)
            max_min_date = max([min(blk.date) for blk in blocks.values() if not blk.empty])
            newdate = newdate[newdate >= max_min_date]
        
        for key , blk in blocks.items():
            blocks[key] = blk.align_secid_date(newsecid , newdate , inplace = inplace)

        return blocks

    @classmethod
    def blocks_ffill(
        cls , blocks : dict[str,DataBlock] , * ,
        fillna : FillNanOption = 'guess' , 
        exclude : Base.alias.NamesType = None ,
        direct_ffill_keys : Base.alias.NamesType = None ,
    ) -> dict[str,DataBlock]:
        """
        Apply forward-fill to each block in the dict, optionally excluding specific keys.

        ``direct_ffill_keys`` lists block keys whose inday axis is not a true
        chronological fold (e.g. ``week``); those use ``stretch=False`` (axis=1
        only). All other keys default to stretched fill.
        """
        exclude = Base.ensure_name_list(exclude , [])
        direct = {cls.data_type_abbr(k) for k in Base.ensure_name_list(direct_ffill_keys , [])}
        fillnas = {key:cls.guess_fillna(key , fillna) for key in blocks}
        for key , blk in blocks.items():
            if key in exclude:
                continue
            stretch = cls.data_type_abbr(key) not in direct
            blk.ffill(fillnas[key] , stretch = stretch)
        return blocks

    @classmethod
    def load_from_db(
        cls , db_src : str , db_key : str , start = None , end = None , * , 
        dates : Base.alias.DateType = None , feature : Base.alias.NamesType = None , use_alt = True , vb_level : Base.lit.VerbosityLevel = 'max'
    ) -> DataBlock:
        """Load the data block from the database"""
        return cls.load_from_db_polars(db_src , db_key , start , end , dates = dates , feature = feature , use_alt = use_alt , vb_level = vb_level)

    @classmethod
    def load_from_db_pandas(
        cls , db_src : str , db_key : str , start = None , end = None , * , 
        dates : Base.alias.DateType = None , feature : Base.alias.NamesType = None , use_alt = True , vb_level : Base.lit.VerbosityLevel = 'max'
    ) -> DataBlock:
        """Load the data block from the database using pandas dataframe , usually slower than polars"""
        dates = Dates(dates , start , end)
        df = DB.loads(db_src , db_key , dates = dates , use_alt=use_alt , vb_level=vb_level)
        _fill_trade_cache(df, db_src, db_key)
        block = cls.from_pandas(df) if len(df) > 0 else cls()
        if feature is None:
            block.set_flags(category = 'raw' , db_src = canonical_db_source(db_src) , db_key = db_key)
        return block

    @classmethod
    def load_from_db_polars(
        cls , db_src : str , db_key : str , start = None , end = None , * , 
        dates : Base.alias.DateType = None , feature : Base.alias.NamesType = None , use_alt = True , vb_level : Base.lit.VerbosityLevel = 'max'
    ) -> DataBlock:
        """Load the data block from the database using polars dataframe , usually faster than pandas"""
        dates = Dates(dates , start , end)
        df = DB.loads_pl(db_src , db_key , dates = dates , use_alt=use_alt , vb_level=vb_level)
        _fill_trade_cache(df, db_src, db_key)
        block = cls.from_polars(df) if df.height > 0 else cls()
        if feature is None:
            block.set_flags(category = 'raw' , db_src = canonical_db_source(db_src) , db_key = db_key)
        return block
        
    @classmethod
    def load_raw(
        cls , db_src : str , db_key : str , start = None , end = None , * ,
        dates : Base.alias.DateType = None , feature : Base.alias.NamesType = None , use_alt = True , vb_level : Base.lit.VerbosityLevel = 'max'
    ) -> DataBlock:
        """
        Load a block from the database, with smart caching for frequent DB keys.

        For DB keys listed in ``FREQUENT_DBS``, a local ``.mmap`` dump is
        maintained and only missing dates are fetched from the database.
        All other keys are loaded directly on each call.
        """
        dates = Dates(dates , start , end)
        db_src = canonical_db_source(db_src)
        if _raw_sources.get():
            block = cls.load_from_db(db_src, db_key, dates=dates, use_alt=use_alt, vb_level=vb_level)
            return block.align(date=dates.dates, feature=feature, inplace=True)
        if f'{db_src}.{db_key}' in FREQUENT_DBS:
            if dates.size >= FREQUENT_MIN_DATES:
                block = cls.load_dump(category = 'raw' , db_src = db_src , db_key = db_key)
                loaded = True
            else:
                block = cls()
                loaded = False
            saved_dates = block.date if block.date is not None else np.array([])
            update_dates = dates.diff(saved_dates , inplace = False)
            if update_dates:
                new_block = cls.load_from_db(db_src , db_key , dates = update_dates , use_alt = use_alt , vb_level = vb_level) # no feature selection here
                block = block.merge_others(new_block , inplace = True)
            if (update_dates and loaded) or not cls.path_raw(db_src , db_key).exists():
                # A cold cache or a merge with new features can lose the raw flags.
                # The block still contains all source columns until the alignment below.
                block.set_flags(category = 'raw' , db_src = db_src , db_key = db_key).save_dump()
            block = block.align(date = dates.dates , feature = feature , inplace = True)
        else:
            block = cls.load_from_db(db_src , db_key , dates = dates , feature = feature , use_alt = use_alt , vb_level = vb_level)
        return block

    @classmethod
    def load_dump(cls , **kwargs) -> DataBlock:
        """
        Load a block from a pre-saved dump file.

        The ``flags`` kwargs determine which path to read from:
        - ``category='preprocess'``: reads from the preprocessed dump path
        - ``category='raw'``: reads from the raw cached dump path

        Supports ``.mmap`` (memory-mapped), ``.pt`` (torch pickle), and
        ``.feather`` formats.  Returns an empty block if no file is found.
        """
        flags = kwargs
        if flags.get('category') == 'preprocess':
            path = cls.path_preprocess(flags['preprocess_key'] , flags.get('frame' , flags.get('type' , 'fit')))
        else:
            path = cls.path_raw(flags['db_src'] , flags['db_key'])
        
        if not path.exists():
            for suffix in get_args(DumpSuffix):
                path = path.with_suffix(suffix)
                if path.exists():
                    break

        if path.exists():
            if path.suffix == '.mmap':
                assert path.is_dir() , path
                data = Load.mmap(path , values=True , index=True)
                block = cls(data['values'] , data['index']['secid'] , data['index']['date'] , data['index']['feature'])
            elif path.suffix == '.pt':
                block = cls(**load_dict(path))
            elif path.suffix == '.feather':
                block = cls.from_pandas(pd.read_feather(path))
            else:
                raise ValueError(f'Unsupported suffix: {path.suffix}')
        else:
            block = cls()
        return block.set_flags(**flags)

    def save_dump(self) -> None:
        """
        save the block to PATH.block
        """
        if self.empty:
            return
        flags = self.flags
        if flags.get('category') == 'raw':
            assert not self.price_adjusted and not self.volume_adjusted , f'price and volume must not be adjusted before saving!'
            db_src = canonical_db_source(flags['db_src'])
            db_key = flags['db_key']
            assert f'{db_src}.{db_key}' in FREQUENT_DBS, f'{db_src}.{db_key} is not a frequent db!'
            path = self.path_raw(db_src, db_key)
        elif flags.get('category') == 'preprocess':
            path = self.path_preprocess(flags['preprocess_key'] , flags.get('frame' , flags.get('type' , 'fit')))
            key = flags['preprocess_key'].lower()
            if key.startswith('y_'):
                # Legacy fallback is read-only: new writes always use Y_*.
                path = path.with_name(f'Y_{key[2:]}{path.suffix}')
        else:
            raise ValueError(f'Unsupported category: {flags.get("category")} , please set correct category before saving!')
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == '.feather':
            assert not path.exists() or path.is_file() , path
            df = self.to_dataframe()
            df.to_feather(path) 
        elif path.suffix == '.mmap':
            assert not path.exists() or path.is_dir() , path
            path.mkdir(parents=True, exist_ok=True)
            Save.mmap(self.values , path , index = {'date' : self.date , 'secid' : self.secid , 'feature' : self.feature})
        elif path.suffix == '.pt':
            assert not path.exists() or path.is_file() , path
            save_dict({'values' : self.values , 'date' : self.date.astype(int) , 'secid' : self.secid.astype(int) , 'feature' : self.feature} , path)
        else:
            raise ValueError(f'Unsupported suffix: {path.suffix}')

    @classmethod
    def fix_dumps(cls) -> None:
        """Fix the dump of the data block to the preferred dump suffix"""
        category_path = PATH.datablock.joinpath('raw')
        category = 'raw'
    
        for path in category_path.iterdir():
            db_src, db_key = path.name.split('.')[:2]
            if db_src != canonical_db_source(db_src):
                continue
            with Logger.Timer(f'{cls.__name__}.{category}.{path.name}.Change_dump_method'):
                new_path = path.with_suffix(PREFERRED_DUMP_SUFFIX)
                block = cls.load_from_db(db_src , db_key , 20070101 , 20241231)
                block.save_dump()
                Logger.success(f'{category}.{path.name} changed to {new_path}')
