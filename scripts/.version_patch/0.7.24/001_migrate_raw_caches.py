# coding: utf-8
# description: Reconcile raw daily caches after database source renaming.
# content: Preserve canonical quotes and valuations, resolving differences from their source table.
# email: False
# mode: os

"""Migrate the two raw cache keys renamed by the v0.7.22 database migration."""
from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.automation.version_patch import Context
from src.data.util.classes.data_block import DataBlock
from src.proj import Logger, PATH
from src.proj.db.io.mmap import ArrayMemoryMap
from src.proj.db.io.torch import torch_load, torch_save
from src.shared.file_ops import atomic_json, fsync_dir, real_tree

__all__ = ['apply', 'verify']

KEYS = ('day', 'day_val')
SUFFIXES = ('.mmap', '.pt', '.feather')
INVENTORY = 'raw-cache-inventory.json'


def _root(ctx: Context) -> Path:
    return real_tree(ctx.root / PATH.datablock.relative_to(PATH.production) / 'raw')


def _paths(root: Path, stem: str) -> list[Path]:
    return [path for ext in SUFFIXES if (path := real_tree(root / (stem + ext))).exists()]


def _read(path: Path) -> DataBlock:
    if path.suffix == '.mmap':
        expected = {'values', 'values/data.bin', 'values/meta.json', 'index.pt'}
        if {p.relative_to(path).as_posix() for p in path.rglob('*')} != expected:
            raise ValueError(f'Unexpected mmap layout: {path}')
        for name in expected:
            real_tree(path / name)
        meta = ArrayMemoryMap.load_metadata(path)
        payload = path / 'values/data.bin'
        if len(meta.shape) != 4 or meta.array_type not in ('Tensor', 'ndarray'):
            raise ValueError(f'Invalid mmap descriptor: {path}')
        if payload.stat().st_size != math.prod(meta.shape) * np.dtype(meta.dtype).itemsize:
            raise ValueError(f'Incomplete mmap payload: {path}')
        axes = torch_load(path / 'index.pt', migrate_stale=False)
        values = np.memmap(payload, mode='c', dtype=meta.dtype, shape=meta.shape)
        import torch
        block = DataBlock(torch.from_numpy(values), **axes)
    elif path.suffix == '.pt':
        block = DataBlock(**torch_load(path, migrate_stale=False))
    else:
        block = DataBlock.from_pandas(pd.read_feather(path))
    if block.empty or block.shape[2] != 1 or any(
        len(axis) != len(np.unique(axis)) for axis in (block.date, block.secid, block.feature)
    ):
        raise ValueError(f'Invalid raw daily cache axes: {path}')
    return block


def _frame(block: DataBlock, pos: int) -> pd.DataFrame:
    return pd.DataFrame(block.values[:, pos, 0, :].numpy(), index=block.secid, columns=block.feature)


def _matches(expected: pd.DataFrame, actual: pd.DataFrame, *, subset: bool) -> bool:
    if not expected.index.isin(actual.index).all() or not expected.columns.isin(actual.columns).all():
        return False
    aligned = expected if subset else expected.reindex(index=actual.index, columns=actual.columns)
    values = actual.reindex(index=aligned.index, columns=aligned.columns)
    return np.array_equal(aligned.to_numpy(), values.to_numpy(), equal_nan=True)


def _reconcile(key: str, old: DataBlock, current: DataBlock, work: Path) -> bool:
    """Stage an mmap only when the canonical cache needs data from the database."""
    positions = {int(date): i for i, date in enumerate(current.date)}
    securities, features = pd.Index(current.secid), pd.Index(current.feature)
    dtype = current.values.numpy().dtype
    repaired: set[int] = set()
    checked = 0
    for i, day in enumerate(old.date):
        date = int(day)
        pos = positions.get(date)
        actual = None if pos is None else _frame(current, pos)
        if actual is not None and _matches(_frame(old, i), actual, subset=True):
            continue
        source = DataBlock.load_from_db('trade', key, dates=[date], vb_level='never')
        if source.empty or source.date.tolist() != [date]:
            raise ValueError(f'trade/{key} missing source date {date}; kept both caches')
        truth = _frame(source, 0)
        checked += 1
        if actual is not None and _matches(truth, actual, subset=False):
            continue
        securities = securities.union(truth.index, sort=False)
        features = features.union(truth.columns.tolist(), sort=False)
        dtype = np.result_type(dtype, truth.to_numpy().dtype)
        truth.to_pickle(work / f'{date}.pkl')
        repaired.add(date)

    Logger.stdout(f'trade/{key}: legacy dates={len(old.date)}, canonical dates={len(current.date)}, '
                  f'source dates checked={checked}, corrected dates={sorted(repaired)}', vb_level=0)
    if not repaired:
        return False

    dates = np.union1d(old.date, current.date)
    securities = securities.sort_values()
    staged = work / 'ready.mmap'
    values = staged / 'values'
    values.mkdir(parents=True)
    shape = (len(securities), len(dates), 1, len(features))
    payload = values / 'data.bin'
    array = np.memmap(payload, mode='w+', dtype=dtype, shape=shape)
    for i, day in enumerate(dates):
        date = int(day)
        frame = pd.read_pickle(work / f'{date}.pkl') if date in repaired else _frame(current, positions[date])
        array[:, i, 0, :] = frame.reindex(index=securities, columns=features).to_numpy()
    array.flush()
    del array
    with payload.open('rb') as stream:
        os.fsync(stream.fileno())
    atomic_json(values / 'meta.json', dict(array_type='Tensor', dtype=str(dtype), shape=shape))
    torch_save(dict(date=dates, secid=securities.to_numpy(), feature=features.to_numpy(dtype=str)), staged / 'index.pt')
    with (staged / 'index.pt').open('rb') as stream:
        os.fsync(stream.fileno())
    fsync_dir(staged)
    restored = _read(staged)
    for i, day in enumerate(dates):
        date = int(day)
        frame = pd.read_pickle(work / f'{date}.pkl') if date in repaired else _frame(current, positions[date])
        if not _matches(frame, _frame(restored, i), subset=False):
            raise ValueError(f'{staged}: staged verification failed for {date}')
    return True


def _recover(root: Path, key: str, work: Path) -> None:
    """Finish or roll back the two directory renames following an interrupted publication."""
    if not work.exists():
        return
    marker = real_tree(work / 'owned')
    if not marker.is_file() or marker.read_bytes() != b'learndl-0.7.24/001':
        if not any(work.iterdir()):
            work.rmdir()
            return
        raise ValueError(f'Unexpected patch workspace: {work}')
    previous = _paths(work, 'previous')
    if previous:
        original = previous[0]
        published = root / f'trade.{key}.mmap'
        if not published.exists():
            target = root / f'trade.{key}{original.suffix}'
            if target.exists():
                raise FileExistsError(target)
            original.rename(target)
        else:
            _read(published)
        fsync_dir(root)
    # Keep the ownership marker until the final unlink, including on a retry
    # after interruption while removing a large retired directory.
    for child in work.iterdir():
        if child == marker:
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()
    marker.unlink()
    work.rmdir()
    fsync_dir(root)


def _migrate(root: Path, key: str) -> None:
    work = real_tree(root / f'.raw-cache-0.7.24-{key}')
    _recover(root, key, work)
    for legacy in _paths(root, f'trade_ts.{key}'):
        old = _read(legacy)
        size = sum(p.stat().st_size for p in legacy.rglob('*') if p.is_file()) if legacy.is_dir() else legacy.stat().st_size
        targets = _paths(root, f'trade.{key}')
        if not targets:
            target = root / f'trade.{key}{legacy.suffix}'
            del old
            legacy.rename(target)
            fsync_dir(root)
            _read(target)
            Logger.stdout(f'Renamed {legacy.name} to {target.name}', vb_level=0)
            continue
        if len(targets) != 1:
            raise ValueError(f'Ambiguous canonical caches: {targets}')
        target = targets[0]
        current = _read(target)
        work.mkdir()
        (work / 'owned').write_bytes(b'learndl-0.7.24/001')
        rebuild = _reconcile(key, old, current, work)
        del old, current
        if rebuild:
            target.rename(work / f'previous{target.suffix}')
            fsync_dir(work)
            fsync_dir(root)
            (work / 'ready.mmap').rename(root / f'trade.{key}.mmap')
            fsync_dir(root)
        legacy.rename(work / legacy.name)
        fsync_dir(root)
        _recover(root, key, work)
        Logger.stdout(f'Retired verified legacy cache {legacy.name} ({size:,} bytes)', vb_level=0)


def apply(ctx: Context) -> None:
    root = _root(ctx)
    # Recover before inventory so a prior interruption cannot hide a canonical path.
    for key in KEYS:
        _recover(root, key, real_tree(root / f'.raw-cache-0.7.24-{key}'))
    expected = [key for key in KEYS if _paths(root, f'trade_ts.{key}') or _paths(root, f'trade.{key}')]
    atomic_json(ctx.backup_dir / INVENTORY, expected)
    for key in KEYS:
        _migrate(root, key)


def verify(ctx: Context) -> bool:
    root = _root(ctx)
    expected = json.loads((ctx.backup_dir / INVENTORY).read_text())
    for key in KEYS:
        if _paths(root, f'trade_ts.{key}') or (root / f'.raw-cache-0.7.24-{key}').exists():
            return False
        targets = _paths(root, f'trade.{key}')
        if bool(targets) != (key in expected):
            return False
        if targets:
            _read(targets[0])
    return True
