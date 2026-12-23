"""Daily FactorSeq source contract and point-in-time compact feature builders."""
from __future__ import annotations

__all__ = ['START', 'CNE', 'source', 'partition_stamps', 'shard_version', 'read_partition', 'features', 'stocks', 'performance']

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.util import DataBlock
from src.proj import CALENDAR, DB
from src.proj.db.io.mmap import ArrayMemoryMap
from .context_audit import MARKET_NAMES
from .numeric import group_metrics, pack, stock_block
from .schema import BuildConfig, FACTORS

START = 20110101
CNE = {'risk_lncap': 'size', 'risk_beta': 'beta'}
CFG = BuildConfig()
NAMES = tuple(f.lstrip('+-') for f in FACTORS)
SIGN = np.array([-1 if f.startswith('-') else 1 for f in FACTORS])


def features(key: str) -> list[str]:
    if key == 'factorseq':
        return [f'{c}__{f}' for c in ('value', 'valid', 'gap', 'never') for f in FACTORS]
    names = MARKET_NAMES if key == 'factormarket' else [
        f'{f}__{m}' for f in NAMES for m in ('ic', 'spread')]
    return [n + suffix for n in names for suffix in ('', '__valid')]


def source(name: str) -> tuple[str, str]:
    return ('models', 'tushare_cne5_exp') if name in CNE else ('stock_factor', name)


def partition_stamps(day: int) -> list[int]:
    """Bound the repair identity to this session's 31 stock files and one exposure file."""
    result = []
    for src, key in dict.fromkeys(map(source, NAMES)):
        try:
            stat = DB.path(src, key, day).stat()
            result.extend((stat.st_size, stat.st_mtime_ns))
        except FileNotFoundError:
            result.extend((0, 0))
    return result


def shard_version(key: str, days: list[int], previous: str) -> str:
    """Only stock ages carry state. Performance needs one prior close and factor cross-section."""
    digest = sha256(CFG.fingerprint.encode())
    listings = _universe()[['list_dt', 'delist_dt']]
    digest.update(pd.util.hash_pandas_object(listings, index=True).to_numpy().tobytes())
    if key == 'factorseq':
        digest.update(previous.encode())
        dates = days
    else:
        prior = int(CALENDAR.td(days[0], -1))
        dates = ([prior] if prior >= START else []) + days
        for day in dates:
            stat = DB.path('trade', 'adjprice', day).stat()
            digest.update(f'{day}/{stat.st_size}/{stat.st_mtime_ns}'.encode())
        dates = dates[:-1]
    for day in dates:
        digest.update(f'{day}/{partition_stamps(day)}'.encode())
    return digest.hexdigest()


def read_partition(name: str, date: int) -> pd.DataFrame:
    """Read original calculator outputs, never closest dates or normalized imputed loads."""
    src, key = source(name)
    frame = DB.load(src, key, date, missing_ok=True, vb_level='never')
    if frame.empty:
        raise FileNotFoundError(f'{src}.{key}@{date}')
    fields = list(CNE.values()) if name in CNE else [name]
    required = {'secid', *fields}
    if name == 'dtop':
        required.update(('dtop__source_observed', 'dtop__source_filled'))
    if (not required.issubset(frame) or frame.secid.isna().any() or frame.secid.duplicated().any()
            or ('date' in frame and not pd.to_numeric(frame.date).eq(date).all())):
        raise ValueError(f'Invalid partition {src}.{key}@{date}')
    return frame.set_index('secid')[fields].apply(pd.to_numeric, errors='raise')


def _universe():
    from src.data import DATAVENDOR
    desc = DATAVENDOR.INFO.get_list_dt(offset=91, keep_columns=['list_dt', 'delist_dt']).sort_index()
    if desc.empty or desc.index.has_duplicates:
        raise ValueError('Invalid independent stock universe')
    return desc


def _raw(day: int, desc: pd.DataFrame) -> np.ndarray:
    risk = read_partition('risk_lncap', day)
    data = pd.DataFrame(index=desc.index)
    for name in NAMES:
        data[name] = risk[CNE[name]] if name in CNE else read_partition(name, day)[name]
    values = data.to_numpy(dtype=float, na_value=np.nan)
    values[~np.isfinite(values)] = np.nan
    values[~((desc.list_dt <= day) & (day < desc.delist_dt)).to_numpy()] = np.nan
    return values


def _seed(days: np.ndarray, offset: int, desc: pd.DataFrame, paths: list[Path]) -> dict:
    """Reconstruct yesterday's last observation. Capped ages stay capped until an observation."""
    if not offset:
        return {}
    day = int(days[offset - 1])
    observed = np.isfinite(_raw(day, desc))
    last = np.where(observed, offset - 1, -1)
    for path in paths:
        if not path.is_dir():
            continue
        idx = ArrayMemoryMap.load(path, values=False, index=True)['index']
        positions = np.flatnonzero(idx['date'] == day)
        if not len(positions):
            continue
        if list(idx['feature']) != features('factorseq'):
            raise ValueError(f'Incompatible stock history at {path}')
        rows = desc.index.get_indexer(idx['secid'])
        old = np.asarray(ArrayMemoryMap(path).view()[:, positions[0], 0, :])[rows >= 0]
        rows = rows[rows >= 0]
        _, _, gap, never = np.split(old, 4, axis=-1)
        age = np.rint(np.expm1(np.nan_to_num(gap) * np.log1p(CFG.age_cap))).astype(int)
        seen = (never == 0) & (age > 0) & ~observed[rows]
        last[rows] = np.where(seen, offset - 1 - age, last[rows])
        break
    else:
        # Standalone queries without a contiguous shard must preserve never-observed semantics.
        for pos in range(offset - 2, -1, -1):
            last = np.where((last < 0) & np.isfinite(_raw(int(days[pos]), desc)), pos, last)
    return dict(last=last, previous=np.full(last.shape, np.nan), offset=offset)


def stocks(start: int, end: int, paths: list[Path]) -> DataBlock:
    days = np.asarray(CALENDAR.range(START, end, 'td'), dtype=int)
    offset = int(days.searchsorted(start))
    dates = days[offset:]
    if not len(dates):
        return DataBlock()
    desc = _universe()
    state = _seed(days, offset, desc, paths)
    result = np.empty((len(desc), len(dates), 1, 4 * len(FACTORS)), dtype=np.float32)
    for i in range(0, len(dates), 16):
        raw = np.stack([_raw(int(day), desc) for day in dates[i:i+16]], axis=1)
        result[:, i:i+16] = stock_block(raw, np.ones(raw.shape[:2], dtype=bool), CFG,
                                        state, compact=True)[0]
    return DataBlock(torch.from_numpy(result), date=dates, secid=desc.index.to_numpy(),
                     feature=np.asarray(features('factorseq')))


def performance(start: int, end: int) -> DataBlock:
    from src.data import DATAVENDOR
    days = np.asarray(CALENDAR.range(START, end, 'td'), dtype=int)
    offset = int(days.searchsorted(start))
    dates = days[offset:]
    if not len(dates):
        return DataBlock()
    desc = _universe()
    history = days[max(0, offset - 1):]
    prices = DATAVENDOR.TRADE.get_specific_data(int(history[0]), int(history[-1]), 'adj', 'close',
                                                prev=False, pivot=True)
    prices = prices.reindex(index=history, columns=desc.index)
    missing = history[~np.isfinite(prices.to_numpy()).any(axis=1)]
    if len(missing):
        raise FileNotFoundError(f'adjusted close missing on {missing[0]}')
    returns = prices.pct_change(fill_method=None).reindex(dates).to_numpy()
    scores = np.full((len(dates), len(FACTORS), 2), np.nan)
    for t in range(int(offset == 0), len(dates)):
        prior = _raw(int(days[offset + t - 1]), desc) * SIGN
        for k in range(len(FACTORS)):
            metrics = group_metrics(prior[:, k], returns[t], CFG.min_performance)
            scores[t, k] = metrics[[0, 3]] * [1, 100]
    values, names = pack({f'{name}__{m}': scores[:, k, j] for k, name in enumerate(NAMES)
                          for j, m in enumerate(('ic', 'spread'))})
    return DataBlock(torch.from_numpy(values[None, :, None, :]), date=dates, secid=np.array([0]),
                     feature=np.asarray(names))
