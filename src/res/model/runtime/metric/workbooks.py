"""Persist and read the epoch-only subset of model training metrics."""
from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import pandas as pd
from openpyxl.workbook import Workbook

from src.proj import Save
from src.shared.file_ops import fsync_dir

__all__ = ['EPOCH_KEYS', 'DATASETS', 'epoch_sheet', 'with_batch_steps', 'legacy_batch_steps',
           'write_summary', 'metric_workbooks', 'read_epoch_totals']

EPOCH_KEYS = ['attempt', 'redo', 'phase', 'epoch']
DATASETS = ('train', 'valid')


def epoch_sheet(name: str) -> bool:
    return any(name.startswith(f'{dataset}_epoch_') for dataset in DATASETS)


def with_batch_steps(frame: pd.DataFrame, counts: pd.Series) -> pd.DataFrame:
    keys = pd.MultiIndex.from_frame(frame[EPOCH_KEYS])
    steps = counts.reindex(keys)
    if steps.isna().any() or (steps < 1).any():
        raise ValueError('Missing batch counts for recorded epochs')
    return frame.assign(batch_steps=steps.to_numpy(dtype='int64'))


def legacy_batch_steps(book: pd.ExcelFile, dataset: str) -> pd.Series:
    """Count full-workbook batch rows without materializing the large sheet."""
    sheet = cast(Workbook, book.book)[f'{dataset}_batch_totals']
    rows = sheet.values
    header = list(next(rows))
    positions = [header.index(key) for key in EPOCH_KEYS]
    counts: Counter[tuple] = Counter()
    for row in rows:
        key = tuple(row[position] for position in positions)
        if any(value is None for value in key):
            raise ValueError(f'Incomplete batch epoch key in {sheet.title}')
        counts[key] += 1
    return pd.Series(counts, index=pd.MultiIndex.from_tuples(list(counts), names=EPOCH_KEYS), dtype='int64')


def write_summary(path: Path, tables: dict[str, pd.DataFrame]) -> None:
    """Publish a complete summary at its final path in one rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.metrics-', dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        Save.dfs(tables, staged)
        with staged.open('rb') as stream:
            os.fsync(stream.fileno())
        staged.replace(path)
        fsync_dir(path.parent)


def metric_workbooks(base: Path) -> dict[str, Path]:
    """Prefer the compact workbook for each checkpoint, falling back to historical detail."""
    return {path.name: path for relative in ('snapshot/metrics', 'snapshot/metrics_full', 'results/metrics')
            for path in sorted((base / relative).glob('model.*.xlsx')) if path.is_file()}


def read_epoch_totals(book: pd.ExcelFile, dataset: str) -> pd.DataFrame:
    frame = pd.read_excel(book, f'{dataset}_epoch_totals')
    if 'batch_steps' in frame or f'{dataset}_batch_totals' not in book.sheet_names:
        return frame
    return with_batch_steps(frame, legacy_batch_steps(book, dataset))
