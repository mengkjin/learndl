"""Rebuild and journal the affected fit and prediction DataBlock files."""
from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from typing import Literal

import numpy as np
import torch

from src.ops.scheduling.rollback_control import RollbackWindow
from src.data.containers.data_block import DataBlock
from src.data.preprocess.core import PreProcessor
from src.data.preprocess.hist_norm import PreProHistNorm
from src.data.preprocess.processors import PrePros
from src.data.preprocess.resume_window import RESUME_KEYS, WINDOW_NAME, publish_window, read_window
from src.proj import CALENDAR, DB, Load, Save
from src.proj.db.io.mmap import ArrayMemoryMap, ArrayMeta
from src.shared.file_ops import fsync_dir

from .transaction import RollbackStage

__all__ = ['preprocess_stages']

_Frame = Literal['fit', 'predict']
_MINUTE_BARS = dict.fromkeys(('15m', '15mraw', '15mt'), '15min') | dict.fromkeys(('30m', '30mcont', '30mt'), '30min')


def _parts(path: Path) -> tuple[Path, ...]:
    mmap = ArrayMemoryMap(path)
    return (mmap.data_path, mmap.meta_path, path / 'index.pt')


def _open_mmap(path: Path) -> DataBlock:
    mmap = ArrayMemoryMap(path)
    index = Load.torch(path / 'index.pt', migrate_stale=False)
    return DataBlock(mmap.view(), **index)


def _prior(key: str, frame: _Frame, canonical: Path) -> DataBlock:
    if all(path.is_file() for path in _parts(canonical)):
        return _open_mmap(canonical)
    if any(path.exists() for path in _parts(canonical)):
        raise ValueError(f'Incomplete existing DataBlock: {canonical}')
    existing = DataBlock.path_preprocess(key, frame)
    if existing != canonical and existing.is_dir():
        return _open_mmap(existing)
    if existing.is_file():
        if existing.suffix == '.pt':
            return DataBlock(**Load.torch(existing, migrate_stale=False))
        if existing.suffix == '.feather':
            from pandas import read_feather
            return DataBlock.from_pandas(read_feather(existing))
    return DataBlock()


def _values(block: DataBlock) -> np.ndarray:
    return block.values.detach().cpu().numpy()


def _features(prior: DataBlock, fresh: DataBlock) -> np.ndarray:
    if prior.empty:
        return fresh.feature
    return np.asarray(list(dict.fromkeys([*fresh.feature, *prior.feature])))


def _copy_dates(target, block: DataBlock, dates: np.ndarray, secids: np.ndarray,
                features: np.ndarray, selected: np.ndarray) -> None:
    if not len(selected):
        return
    source = _values(block)
    rows = np.searchsorted(secids, block.secid)
    feature_indices = {name: i for i, name in enumerate(features)}
    columns = np.asarray([feature_indices[name] for name in block.feature], dtype=int)
    intra = np.arange(block.shape[2])
    stride = max(1, (64 << 20) // max(1, source.shape[0] * source.shape[2] * source.shape[3] * source.itemsize))
    for offset in range(0, len(selected), stride):
        chunk = selected[offset:offset + stride]
        dest_dates = np.searchsorted(dates, block.date[chunk])
        target[np.ix_(rows, dest_dates, intra, columns)] = source[:, chunk]


@dataclass(frozen=True)
class _Block:
    key: str
    frame: _Frame
    window: RollbackWindow

    @property
    def path(self) -> Path:
        return DataBlock.path_preprocess(self.key, self.frame, find_if_not_exists=False)

    @property
    def norm(self) -> Path | None:
        if self.frame == 'fit' and PreProHistNorm.has_histnorm(DataBlock.data_type_abbr(self.key)):
            return PreProHistNorm.norm_path(self.key)
        return None

    @property
    def outputs(self) -> tuple[Path, ...]:
        files = _parts(self.path)
        if self.key in RESUME_KEYS:
            files += (self.path / WINDOW_NAME,)
        if (norm := self.norm) is not None:
            files += (norm,)
        return files

    def processor(self) -> PreProcessor:
        from src.res.factor.loader.blocks import FactorCategory1Loader
        processor = PrePros.get_processor(self.key, self.frame, factor_loader=FactorCategory1Loader)
        processor.load_end = self.window.cutoff
        if self.frame == 'predict':
            processor.load_start = int(CALENDAR.td(self.window.cutoff, processor.predict_start))
        return processor

    def first(self, processor: PreProcessor) -> int:
        affected = self.window.derived_start if self.key.startswith('y') else self.window.source_start
        return max(affected, processor.load_start)

    def scoped(self, processor: PreProcessor, first: int) -> DataBlock:
        block = processor.pre_process(start=first, end=self.window.cutoff)
        if not block.empty and processor.DateChunkYears and processor.ChunkFillNan is not None:
            block = block.fillna(processor.ChunkFillNan).mask_values(mask=processor.mask)
        return block

    def write(self) -> None:
        processor = self.processor()
        path = self.path
        with DataBlock.preprocess_lock(self.key, self.frame):
            prior = _prior(self.key, self.frame, path)
            first = processor.load_start if prior.empty else self.first(processor)
            fresh = (
                processor.load_with_extension(reconstruct=True) if prior.empty else
                self.scoped(processor, first)
            )
            if fresh.empty or not len(fresh.date) or fresh.date[0] < first or fresh.date[-1] > self.window.cutoff:
                raise ValueError(f'Incomplete correction range for {self.frame}/{self.key}')
            if not prior.empty and prior.shape[2] != fresh.shape[2]:
                raise ValueError(f'Changed intraday axis for {self.frame}/{self.key}')
            old_days = np.asarray([], dtype=int) if prior.empty else np.flatnonzero(
                (prior.date < first) | (prior.date > self.window.cutoff),
            )
            previous_dates = np.asarray([], dtype=int) if prior.empty else prior.date[old_days]
            if not prior.empty and set(prior.date).difference(previous_dates, fresh.date):
                raise ValueError(f'The correction would drop published dates for {self.frame}/{self.key}')
            dates = np.union1d(previous_dates, fresh.date)
            secids = fresh.secid if prior.empty else np.union1d(prior.secid, fresh.secid)
            features = _features(prior, fresh)
            shape = (len(secids), len(dates), fresh.shape[2], len(features))
            path.parent.mkdir(parents=True, exist_ok=True)
            scratch = path.with_name(f'.{path.name}.rollback-build')
            if scratch.exists():
                shutil.rmtree(scratch)
            try:
                staged = ArrayMemoryMap(scratch).prepare()
                dtype = _values(fresh).dtype if prior.empty else np.result_type(_values(prior), _values(fresh))
                size = int(np.prod(shape)) * dtype.itemsize
                with staged.data_path.open('wb') as stream:
                    if allocate := getattr(os, 'posix_fallocate', None):
                        allocate(stream.fileno(), 0, size)
                    else:
                        stream.truncate(size)
                values = np.memmap(staged.data_path, mode='r+', dtype=dtype, shape=shape)
                values.fill(np.nan)
                _copy_dates(values, prior, dates, secids, features, old_days)
                _copy_dates(values, fresh, dates, secids, features, np.arange(len(fresh.date)))
                values.flush()
                del values
                with staged.data_path.open('rb') as stream:
                    os.fsync(stream.fileno())
                ArrayMeta('Tensor', str(dtype), shape).to_json(staged.meta_path)
                Save.torch({'secid': secids, 'date': dates, 'feature': features}, staged.path / 'index.pt')
                path.joinpath('values').mkdir(parents=True, exist_ok=True)
                for source, target in zip(_parts(staged.path), _parts(path), strict=True):
                    os.replace(source, target)
                fsync_dir(path)
                values = np.memmap(ArrayMemoryMap(path).data_path, mode='r', dtype=dtype, shape=shape)
                if self.key in RESUME_KEYS:
                    publish_window(path, values, dates, secids, features)
                if (norm := self.norm) is not None and (first <= processor.hist_end or not norm.is_file()):
                    block = DataBlock(torch.from_numpy(values), secids, dates, features)
                    PreProHistNorm.calculate(block, self.key, processor.hist_start, processor.hist_end)
            finally:
                if scratch.exists():
                    shutil.rmtree(scratch)

    def verify(self) -> None:
        processor = self.processor()
        block = _open_mmap(self.path)
        first = self.first(processor)
        rebuilt = self.scoped(processor, first)
        if rebuilt.empty or not set(rebuilt.date).issubset(block.date):
            raise ValueError(f'Unverified DataBlock dates for {self.frame}/{self.key}')
        if not set(rebuilt.secid).issubset(block.secid) or not set(rebuilt.feature).issubset(block.feature):
            raise ValueError(f'Unverified DataBlock coordinates for {self.frame}/{self.key}')
        rows = np.searchsorted(block.secid, rebuilt.secid)
        days = np.searchsorted(block.date, rebuilt.date)
        intra = np.arange(rebuilt.shape[2])
        feature_indices = {name: i for i, name in enumerate(block.feature)}
        columns = np.asarray([feature_indices[name] for name in rebuilt.feature], dtype=int)
        expected = _values(rebuilt)
        actual = _values(block)
        for index, day in enumerate(days):
            np.testing.assert_allclose(actual[np.ix_(rows, np.asarray([day]), intra, columns)],
                                       expected[:, index:index + 1], equal_nan=True)
        if self.key in RESUME_KEYS and read_window(self.path) is None:
            raise ValueError(f'Missing current resume signature for {self.frame}/{self.key}')
        if (norm := self.norm) is not None:
            tensors = Load.torch(norm, migrate_stale=False)
            if not all(tensors[key].isfinite().all() for key in ('avg', 'std')):
                raise ValueError(f'Invalid training normalization for {self.key}')


def preprocess_stages(
    window: RollbackWindow, keys: Sequence[str] | None = None, *, rebuilt_outputs: Collection[Path] = (),
) -> tuple[RollbackStage, ...]:
    """Rebuild each enabled processor with available inputs as a restartable step."""
    selected = PrePros.enabled_keys() if keys is None else keys
    days = tuple(map(int, CALENDAR.range(window.source_start, window.cutoff, 'td', until_today=False)))
    projected = frozenset(rebuilt_outputs)
    missing_minute = set()
    for key in selected:
        if key in _MINUTE_BARS:
            tables = [('trade', _MINUTE_BARS[key])]
        elif key in ('minc', 'mincr'):
            from src.data.transform.min_chars._catalog import selected_by_db_key
            tables = [('min_chars', table) for table in selected_by_db_key()]
        else:
            continue
        if not any(DB.path(source, table, date, use_alt=True).is_file()
                   or DB.path(source, table, date) in projected
                   for source, table in tables for date in days):
            missing_minute.add(key)
    stages = []
    frames: tuple[_Frame, ...] = ('fit', 'predict')
    for frame in frames:
        for key in selected:
            block = _Block(key, frame, window)
            if key in missing_minute:
                prior = _prior(key, frame, block.path)
                if not prior.empty:
                    for index in np.flatnonzero(np.isin(prior.date, days)):
                        if np.isfinite(_values(prior)[:, index]).any():
                            raise ValueError(f'Cannot rebuild published {frame}/{key} without its minute source')
                continue
            stages.append(RollbackStage(f'datablock-{frame}-{key}', block.outputs, block.write, block.verify))
    return tuple(stages)
