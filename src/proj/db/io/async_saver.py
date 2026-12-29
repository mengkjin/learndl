"""Async save utilities"""
from __future__ import annotations
import concurrent.futures
import pandas as pd
import threading
from pathlib import Path
from datetime import datetime
from copy import deepcopy
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any   , TypeVar , cast , TYPE_CHECKING
from collections.abc import Callable, Mapping

from src.proj.core import strPath , strPaths
from src.proj.log import Logger
from concurrent.futures import Future , CancelledError
from .torch import torch_save
from .tarfile import normalize_tar_members, packing
from .dataframe import save_df , save_dfs_router
from .figure import figs_to_pdf
from .table_schema import normalize_frame, validate_write_path
from src.proj.db.basic import TAR_SUFFIXES

if TYPE_CHECKING:
    import polars as pl

__all__ = ['AsyncSaver', 'async_prefix']

T = TypeVar('T')
_verified_writes: ContextVar[dict[Future, str] | None] = ContextVar('verified_async_writes', default=None)

_write_executor: ContextVar[concurrent.futures.ThreadPoolExecutor | None] = ContextVar('write_executor', default=None)

def _prepare_data(data : T , *, copy_for_safety : bool = True) -> T:
    """
    prepare torch data for async save , move to cpu and clone for safety
    for dict and list, recursively call _prepare_torch_data
    """
    if not copy_for_safety:
        return data
    if data.__class__.__qualname__ == 'Tensor':
        return cast(T, data.detach().cpu().clone()) # type: ignore
    elif isinstance(data, dict):
        return cast(T, {k: _prepare_data(v) for k, v in data.items()})
    elif isinstance(data, list):
        return cast(T, [_prepare_data(v) for v in data])
    else:
        if data.__class__.__qualname__ not in ['DataFrame', 'Figure', 'ndarray']:
            Logger.warning(f'data is of type {type(data)}, will be copied for safety')
        return deepcopy(data)

def _wait_futures(futures : list[Future] , raise_first_error : bool = False , *,
                  ignore_cancelled : bool = True) -> list[BaseException]:
    """
    wait for all futures to complete
    return a list of exceptions if any future raises an exception
    """
    errors : list[BaseException] = []

    for future in futures:
        try:
            future.result()
        except BaseException as e:
            if ignore_cancelled and isinstance(e, CancelledError):
                continue
            errors.append(e)
            if raise_first_error:
                raise
    return errors

def async_prefix(prefix : str | None = None) -> str:
    """
    get the async prefix
    """
    return f'(Async) {prefix}' if prefix else ''

class AsyncSaver:
    """
    AsyncSaver is a class that provides a way to save data asynchronously using a global thread pool.

    use AsyncSaver.torch, AsyncSaver.df, AsyncSaver.dfs, AsyncSaver.figs to save data asynchronously.

    Args:
        object: torch object, dataframe, dictionary of dataframes, or dictionary of figures
        path: save path
        copy_for_safety: if True, copy the figures for safety
        future_group: group name for the future , used for waiting for all futures in the group to complete or cancel
        **kwargs: kwargs for figs_to_pdf
    
    Returns:
        future: concurrent.futures.Future object
            call future.result() to wait for the save to complete
            call future.done() to check if the save is complete
            call future.cancel() to cancel the save
    """
    _executor_lock = threading.Lock()
    _futures_lock = threading.Lock()
    _futures : dict[Future , str] = {}

    @classmethod
    def executor(cls) -> concurrent.futures.ThreadPoolExecutor:
        """
        ensure the executor is created
        """
        with cls._executor_lock:
            if not hasattr(cls , '_executor'):
                cls._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        return cls._executor

    @classmethod
    def _register_future(cls , future : Future , future_group : str | None = None) -> None:
        """
        register the future with the future group
        """
        cls.clean_up_futures()
        future_group = future_group or 'unspecified'
        with cls._futures_lock:
            cls._futures[future] = future_group
        tracked = _verified_writes.get()
        if tracked is not None:
            tracked[future] = future_group

        def _cleanup(done_future : Future) -> None:
            with cls._futures_lock:
                cls._futures.pop(done_future , None)
        future.add_done_callback(_cleanup)

    @classmethod
    def submit(cls , func : Callable , *args , future_group : str | None = None , **kwargs) -> Future:
        """
        submit the function to the executor
        """
        executor = _write_executor.get() or cls.executor()
        future = executor.submit(func , *args , **kwargs)
        cls._register_future(future , future_group)
        return future

    @classmethod
    def clean_up_futures(cls) -> None:
        """
        remove all futures that are done or cancelled
        """
        with cls._futures_lock:
            for future in list(cls._futures):
                if future.done() or future.cancelled():
                    cls._futures.pop(future)

    @classmethod
    def pending_futures(cls , future_group : str | None = None) -> list[Future]:
        """
        get the pending futures for the future group
        """
        if (tracked := _verified_writes.get()) is not None:
            return [future for future, group in tracked.items()
                    if not future.done() and (not future_group or group == future_group)]
        cls.clean_up_futures()
        with cls._futures_lock:
            if future_group:
                return [future for future in cls._futures if cls._futures[future] == future_group]
            else:
                return [future for future in cls._futures]

    @classmethod
    @contextmanager
    def write_scope(cls, writes: dict[Future, str], executor: concurrent.futures.ThreadPoolExecutor):
        """Collect writes and limit waits to one owner, across computation and finalization."""
        token = _verified_writes.set(writes)
        worker = _write_executor.set(executor)
        try:
            yield
        finally:
            _write_executor.reset(worker)
            _verified_writes.reset(token)

    @classmethod
    @contextmanager
    def verified_writes(cls):
        """Retain finished writes until a checkpoint or finalizer confirms them."""
        token = _verified_writes.set({})
        try:
            try:
                yield
            except BaseException as error:
                try:
                    cls.wait_all(caller_name='verified writes')
                except BaseException as save_error:
                    error.add_note(f'Asynchronous write failed during cleanup: {save_error}')
                raise
            else:
                cls.wait_all(caller_name='verified writes')
        finally:
            _verified_writes.reset(token)

    @classmethod
    def wait_all(cls , future_group : str | None = None , raise_first_error : bool = False , caller_name : str | None = None) -> list[BaseException]:
        """
        wait for all futures in the future group to complete
        """
        tracked = _verified_writes.get()
        futures = (cls.pending_futures(future_group) if tracked is None else
                   [future for future, group in tracked.items() if not future_group or group == future_group])
        if futures:
            time_start = datetime.now()
            exceptions = _wait_futures(futures, raise_first_error=raise_first_error and tracked is None,
                                       ignore_cancelled=tracked is None)
            if tracked is not None:
                for future in futures:
                    tracked.pop(future)
                if exceptions:
                    raise exceptions[0]
            time_cost = datetime.now() - time_start
            if time_cost.total_seconds() > 1:
                group_str = f" in group {future_group}" if future_group else ""
                caller_str = f"{caller_name} >> " if caller_name else ""
                msg = f'{caller_str}Waited {time_cost.total_seconds():.1f} seconds for {len(futures)} AsyncSaver{group_str} to complete'
                Logger.note(msg , vb_level = 'max')
            return exceptions
        else:
            return []

    @classmethod
    def cancel_all(cls , future_group : str | None = None) -> None:
        """
        cancel all futures in the future group
        """
        futures = cls.pending_futures(future_group)
        for future in futures:
            future.cancel()

    @classmethod
    def shutdown(cls , wait : bool = True , cancel_futures : bool = False) -> None:
        """
        shutdown the executor
        """
        with cls._executor_lock:
            if hasattr(cls , '_executor'):
                cls._executor.shutdown(wait=wait , cancel_futures=cancel_futures)

        with cls._futures_lock:
            cls._futures.clear()

    @classmethod
    def torch(
        cls , 
        obj : Any , path : strPath , copy_for_safety : bool = True , * , 
        future_group : str | None = None , prefix : str | None = None , **kwargs
    ) -> Future:
        """
        async save torch object to path
        Args:
            obj: torch object to save
            path: save path
            copy_for_safety: if True, copy the object for safety
            future_group: group name for the future , used for waiting for all futures in the group to complete or cancel
            **kwargs: kwargs for torch.save
        
        Returns:
            future: concurrent.futures.Future object
        """
        obj = _prepare_data(obj, copy_for_safety = copy_for_safety)
        kwargs = kwargs | {'prefix': async_prefix(prefix) , 'future_group': future_group}
        return cls.submit(torch_save, obj, path, **kwargs)

    @classmethod
    def df(
        cls , 
        df : pd.DataFrame | pl.DataFrame , path : strPath , copy_for_safety : bool = True , * ,
        future_group : str | None = None , prefix : str | None = None , **kwargs
    ) -> Future:
        """
        async save dataframe to path
        Args:
            df: dataframe to save
            path: save path
            copy_for_safety: if True, copy the dataframe for safety
            future_group: group name for the future , used for waiting for all futures in the group to complete or cancel
            **kwargs: kwargs for save_df
        
        Returns:
            future: concurrent.futures.Future object
        """
        df = normalize_frame(df)
        if len(df) or kwargs.get('empty_ok', False):
            validate_write_path(df, Path(path))
        df = _prepare_data(df, copy_for_safety = copy_for_safety)
        kwargs = kwargs | {'footnote': True , 'prefix': async_prefix(prefix) , 'future_group': future_group}
        return cls.submit(save_df, df, path, **kwargs)

    @classmethod
    def dfs(
        cls , 
        dfs : Mapping[str , pd.DataFrame | pl.DataFrame] , path : strPath , copy_for_safety : bool = False , * ,
        future_group : str | None = None , prefix : str | None = None , meta : dict[str, Any] | None = None , **kwargs
    ) -> Future:
        """
        async save multiple dataframes to path (excel if suffix is .xlsx, tar if path in [.tar, .tar.gz, .tar.bz2, .tar.xz, .tar.zst])
        
        Args:
            dfs: dictionary of dataframes to save
            path: save path , should be a .xlsx file or a tar file
            copy_for_safety: if True, copy the dataframes for safety
            future_group: group name for the future , used for waiting for all futures in the group to complete or cancel
            **kwargs: kwargs for dfs_to_excel
        Returns:
            future: concurrent.futures.Future object
        """
        if Path(path).name.endswith(TAR_SUFFIXES):
            dfs = normalize_tar_members(dfs)
        dfs = _prepare_data(dfs, copy_for_safety = copy_for_safety)
        kwargs = kwargs | {'prefix': async_prefix(prefix) , 'future_group': future_group}
        return cls.submit(save_dfs_router, dfs, path, meta = meta, **kwargs)

    @classmethod
    def figs(
        cls , 
        figs , path : strPath , copy_for_safety : bool = False , * ,
        future_group : str | None = None , prefix : str | None = None , **kwargs
    ) -> Future:
        """
        async save multiple figures to path (pdf format)
        Args:
            figs: dictionary of figures to save
            path: save path
            copy_for_safety: if True, copy the figures for safety
            future_group: group name for the future , used for waiting for all futures in the group to complete or cancel
            **kwargs: kwargs for figs_to_pdf
        
        Returns:
            future: concurrent.futures.Future object
        """
        # Ensure Agg (or explicit MPLBACKEND) before worker-thread savefig/close.
        from src.proj.util.functional.mpl_config import configure_matplotlib
        configure_matplotlib()
        figs = _prepare_data(figs, copy_for_safety = copy_for_safety)
        kwargs = kwargs | {'prefix': async_prefix(prefix) , 'future_group': future_group}
        return cls.submit(figs_to_pdf, figs, path, **kwargs)

    @classmethod
    def pack(
        cls , 
        source_path : strPath | strPaths , target_path : strPath , overwrite = False , * ,
        future_group : str | None = None , prefix : str | None = None , **kwargs
    ) -> Future:
        """
        pack the source path to the target path
        """
        kwargs = kwargs | {'prefix': async_prefix(prefix) , 'future_group': future_group}
        return cls.submit(packing, source_path, target_path, overwrite = overwrite, **kwargs)
