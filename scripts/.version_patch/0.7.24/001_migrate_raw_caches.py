# coding: utf-8
# description: Reconcile raw daily caches after database source renaming.
# content: Rename the validated legacy cache; refill newer dates on demand.
# email: False
# mode: os

"""Migrate the two raw cache keys renamed by the v0.7.22 database migration."""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.automation.version_patch import Context
from src.data.util.classes.data_block import DataBlock
from src.proj import Logger, PATH
from src.proj.db.io.mmap import ArrayMemoryMap
from src.proj.db.io.torch import torch_load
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
    # If the quick replacement died before publication, keep all displaced
    # caches recoverable until the legacy dump passes validation again.
    displaced = _paths(work, f'trade.{key}')
    if displaced:
        if _paths(root, f'trade_ts.{key}'):
            for item in displaced:
                target = real_tree(root / item.name)
                if target.exists():
                    raise FileExistsError(target)
                item.rename(target)
            fsync_dir(root)
        else:
            published = _paths(root, f'trade.{key}')
            if len(published) != 1:
                raise ValueError(f'Missing or ambiguous published cache for {key}')
            _read(published[0])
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
    legacy = _paths(root, f'trade_ts.{key}')
    if not legacy:
        return
    if len(legacy) != 1:
        raise ValueError(f'Ambiguous legacy cache formats: {legacy}')
    old = legacy[0]
    _read(old)
    target = root / f'trade.{key}{old.suffix}'
    current = _paths(root, f'trade.{key}')
    if current:
        # Retain the displaced dumps until the legacy inode is published.
        for path in current:
            _read(path)
        work.mkdir()
        (work / 'owned').write_bytes(b'learndl-0.7.24/001')
        for path in current:
            path.rename(work / path.name)
        fsync_dir(work)
        fsync_dir(root)
    old.rename(target)
    fsync_dir(root)
    _read(target)
    Logger.stdout(f'Renamed {old.name} to {target.name}; newer dates will load on demand', vb_level=0)
    _recover(root, key, work)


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
