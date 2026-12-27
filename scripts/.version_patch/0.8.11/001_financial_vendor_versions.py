# coding: utf-8
# author: Learndl
# date: 2026-12-27
# description: Add version history columns to the existing financial partitions.
# content: Back up legacy Feather files and verify their compatibility projections.
# email: False
# mode: os
"""Migrate existing financial Feather files to the vendor version format."""
from __future__ import annotations

from os import replace
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pandas as pd

from src.data.download.tushare.basic.financial import APIS
from src.ops.version_patch import Context
from src.proj import DB, Logger
from src.proj.db.io.dataframe import save_df
from src.proj.db.io.output_lock import output_lock
from src.proj.db.io.vendor_versions import VERSION_COLUMNS, legacy_rows, version_columns
from src.shared.file_ops import atomic_bytes, fsync_dir


def _partitions() -> list[tuple[str, Path]]:
    result = []
    for table in APIS:
        parent = DB.DBPath.Parent('financial', table)
        for path in sorted(parent.glob(f'*/*{table}*.feather')):
            match = re.fullmatch(rf'{table}\.(\d{{4}})(0331|0630|0930|1231)\.feather', path.name)
            if match and path.parent.name == str(int(match[1])):
                if not path.is_file() or path.is_symlink():
                    raise ValueError(f'Unexpected financial partition: {path}')
                result.append((table, path))
    return result


def _backup(ctx: Context, table: str, path: Path) -> Path:
    return ctx.backup_dir / table / path.parent.name / path.name


def _progress(index: int, total: int, table: str, path: Path, action: str) -> None:
    if index == 1 or index % 25 == 0 or index == total:
        Logger.info(f'Financial version migration {action} {index}/{total} {table}/{path.name}')


def apply(ctx: Context) -> None:
    """Migrate each partition independently under the established patch lease."""
    targets = _partitions()
    Logger.info(f'Financial version migration inspecting {len(targets)} partitions')
    for index, (table, path) in enumerate(targets, 1):
        with output_lock(path):
            rows = pd.read_feather(path)
            migrated = version_columns(rows)
            if migrated is not rows:
                saved = _backup(ctx, table, path)
                atomic_bytes(saved, path.read_bytes(), replace=False)
                with TemporaryDirectory(dir=path.parent, prefix='.financial-migration-') as folder:
                    staged = Path(folder) / path.name
                    if not save_df(migrated, staged, empty_ok=True, vb_level=0):
                        raise OSError(f'Could not migrate {path}')
                    pd.testing.assert_frame_equal(rows, legacy_rows(pd.read_feather(staged)))
                    replace(staged, path)
                    fsync_dir(path.parent)
        _progress(index, len(targets), table, path, 'prepared')


def verify(ctx: Context) -> bool:
    """Verify the new format and the unchanged original payload wherever copied."""
    targets = _partitions()
    for index, (table, path) in enumerate(targets, 1):
        raw = pd.read_feather(path)
        if not set(VERSION_COLUMNS).issubset(raw.columns):
            raise ValueError(f'Incomplete financial version migration: {path}')
        saved = _backup(ctx, table, path)
        if saved.is_file():
            pd.testing.assert_frame_equal(pd.read_feather(saved), legacy_rows(raw))
        _progress(index, len(targets), table, path, 'verified')
    Logger.info(f'Financial version migration verified {len(targets)} partitions')
    return True
