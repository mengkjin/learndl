"""File-backed feature rows with exact trading-session and calendar-month indexing."""
from __future__ import annotations

from tempfile import TemporaryFile

import numpy as np
import torch

from src.data.util import DataBlock
from src.proj import DB, PATH
from src.proj.db.io.snapshot import snapshot_active
from src.shared.numeric.ht_master import COLUMNS, MISSING, WINDOWS
from .panels import read_panel

__all__ = ['load_rows', 'positions']


def load_rows(key: str, dates: np.ndarray) -> tuple[DataBlock, torch.Tensor]:
    """Reserve index zero for missing history. NaN in the grid means no prediction today."""
    width = len(COLUMNS[key])
    ids_by_day: list[np.ndarray] = []
    universe: set[int] = set()
    PATH.minibatch.mkdir(parents=True, exist_ok=True)

    def versions():
        if snapshot_active():
            return []
        return [(s.st_ino, s.st_size, s.st_mtime_ns) for d in dates
                if (path := DB.path('exposure', key, int(d))).exists() for s in [path.stat()]]

    before = versions()
    with TemporaryFile(dir=PATH.minibatch) as stream:
        stream.write(np.full(width, MISSING, dtype=np.float32).tobytes())
        for day in dates:
            frame = read_panel(key, int(day))
            universe.update(frame.index.tolist())
            active = frame.dropna(how='all')
            ids_by_day.append(active.index.to_numpy(dtype=np.int64))
            stream.write(active.fillna(MISSING).to_numpy(dtype=np.float32).tobytes())
        if before != versions():
            raise RuntimeError(f'{key} changed during import, retry after preparation')
        stream.flush()
        rows = np.memmap(stream, dtype=np.float32, mode='c').reshape(-1, width)
    stocks = np.array(sorted(universe), dtype=np.int64)
    grid = np.full((len(dates), len(stocks)), np.nan, dtype=np.float64)
    offset = 1
    for row, ids in zip(grid, ids_by_day, strict=True):
        row[np.searchsorted(stocks, ids)] = np.arange(offset, offset + len(ids))
        offset += len(ids)
    return DataBlock(torch.from_numpy(grid.T)[:, :, None, None], stocks, dates, [key+'_row']), torch.from_numpy(rows)


def positions(key: str, dates: np.ndarray) -> torch.Tensor:
    """Trading-day positions. -1 denotes pre-history, never a Python negative index."""
    length, step = WINDOWS[key]
    today = np.arange(len(dates))
    if key == 'htf64':
        months = dates // 100
        ends = today[months != np.roll(months, -1)]
        prior = np.searchsorted(ends, today, side='left')
        lookup = prior[:, None] - np.arange(length-1, 0, -1)
        padded = np.r_[-1, ends]
        return torch.from_numpy(np.column_stack((padded[np.maximum(0, lookup + 1)], today)))
    return torch.from_numpy(np.maximum(-1, today[:, None] - np.arange(length-1, -1, -1) * step))
