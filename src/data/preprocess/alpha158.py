"""Read validated raw Alpha158 tables into one indexed, process-local training snapshot."""
from __future__ import annotations

from tempfile import TemporaryFile

import numpy as np
import torch

from src.data.util import DataBlock
from src.proj import DB, PATH
from src.proj.db.io.snapshot import snapshot_active
from src.shared.numeric.qlib import ALPHA158

__all__ = ['ALPHA158_START_DATE', 'read_alpha158_day', 'load_alpha158_rows']

ALPHA158_START_DATE = 20100101

_REPAIR = 'PYTHONPATH=. .venv/bin/python scripts/2_data/3_backfill_alpha158.py'
_NULLABLE = np.array([name.startswith(('RSQR', 'CORR', 'CORD')) for name in ALPHA158])


def _versions(dates: np.ndarray) -> dict[int, tuple[int, int, int]]:
    """Detect daily files replaced during a long import outside a managed snapshot."""
    versions = {}
    if not snapshot_active():
        for day in dates.tolist():
            try:
                info = DB.path('exposure', 'alpha158', day).stat()
            except FileNotFoundError:
                continue  # The reader supplies the missing-date diagnostic.
            versions[day] = (info.st_ino, info.st_size, info.st_mtime_ns)
    return versions


def read_alpha158_day(date: int) -> tuple[np.ndarray, np.ndarray]:
    """Return unique security ids and raw Alpha158 values with their original NaNs."""
    frame = DB.load('exposure', 'alpha158', date, vb_level='never')
    if frame.empty:
        raise FileNotFoundError(f'Missing exposure/alpha158 for {date}. Backfill with {_REPAIR}')
    if (tuple(frame.columns) != ('secid', *ALPHA158) or frame['secid'].dtype != np.int64
            or not frame['secid'].is_unique or not (frame.dtypes.iloc[1:] == np.float32).all()):
        raise ValueError(f'Invalid exposure/alpha158 schema or duplicate secid for {date}. Run {_REPAIR} --overwrite True')
    values = frame.iloc[:, 1:].to_numpy(copy=True, dtype=np.float32)
    missing = np.isnan(values)
    sentinel = np.finfo(np.float32).min
    if np.isinf(values).any() or (values == sentinel).any() or (missing.any(axis=0) & ~_NULLABLE).any():
        raise ValueError(f'Invalid exposure/alpha158 values for {date}. Run {_REPAIR} --overwrite True')
    return frame['secid'].to_numpy(copy=True), values


def load_alpha158_rows(dates: np.ndarray) -> tuple[DataBlock, torch.Tensor]:
    """Return a compact stock/date row index and file-backed [observations, 158] values.

    Read each date once, without a separate pass to discover the stock universe.
    The temporary file has no persistent cache identity. Its mapping lives only
    as long as the returned tensor, shared by all fits and epochs in this run.
    """
    if not len(dates):
        raise ValueError('No trading dates for exposure/alpha158')
    PATH.minibatch.mkdir(parents=True, exist_ok=True)
    daily_ids: list[np.ndarray] = []
    universe: set[int] = set()
    versions = _versions(dates)
    with TemporaryFile(dir=PATH.minibatch) as stream:
        for date in dates:
            ids, features = read_alpha158_day(int(date))
            daily_ids.append(ids)
            universe.update(ids.tolist())
            # Distinguish a defined row with undefined statistics from an absent stock.
            # MASTER restores these NaNs before calculating cross-sectional medians.
            features[np.isnan(features)] = np.finfo(np.float32).min
            stream.write(features.tobytes(order='C'))
        if versions != _versions(dates):
            raise RuntimeError('Alpha158 files changed during loading. Retry after the update completes.')
        stream.flush()
        rows = np.memmap(stream, dtype=np.float32, mode='c').reshape(-1, len(ALPHA158))
    stocks = np.array(sorted(universe), dtype=np.int64)
    # NaN marks absent stocks. Float64 keeps exact row indices beyond 2**24.
    index = np.full((len(dates), len(stocks)), np.nan, dtype=np.float64)
    offset = 0
    for row, ids in zip(index, daily_ids, strict=True):
        row[np.searchsorted(stocks, ids)] = np.arange(offset, offset + len(ids))
        offset += len(ids)
    block = DataBlock(torch.from_numpy(index.T)[:, :, None, None], stocks, dates, ['alpha158_row'])
    return block, torch.from_numpy(rows)
