"""Manual and incremental daily panel construction for the Huatai research schedules."""
from __future__ import annotations

from collections.abc import Iterator
from itertools import groupby

import numpy as np
import pandas as pd
import torch

from src.data.preprocess.alpha158 import read_alpha158_day
from src.data.util.prices.factors import effective_factors
from src.proj import CALENDAR, DB, Const, Logger
from src.proj.db.io.output_lock import output_lock
from src.shared.numeric.qlib import ALPHA158, alpha158
from .flow import money_flow
from .fundamental import accounts, revisions, technical
from src.shared.numeric.ht_master import COLUMNS, MISSING

__all__ = ['calculate_panels', 'prepare', 'clean', 'partial_alpha', 'read_panel']

_PRICES = ('open', 'close', 'high', 'low', 'vwap')


def clean(frame: pd.DataFrame, risk: pd.DataFrame) -> pd.DataFrame:
    """Five MADs, then within-industry regression on size, then population z-score.

    Use only the observed rows of each column. Unclassified names retain a
    cross-sectional residual and a missing size gets the observed median.
    """
    data = frame.replace([np.inf, -np.inf], np.nan).astype(float)
    center = data.median()
    mad = (data - center).abs().median()
    spread = mad.where(mad > 0, data.std(ddof=0))
    data = data.clip(center - 5 * spread, center + 5 * spread, axis=1)
    aligned = risk.reindex(frame.index)
    ind = aligned[list(Const.Factor.RISK.indus)].fillna(0).to_numpy()
    group = np.where(ind.sum(1) == 1, ind.argmax(1), -1)
    size = aligned['size'].replace([np.inf, -np.inf], np.nan)
    size = size.fillna(size.median() if size.notna().any() else 0.)
    sx = pd.DataFrame(np.broadcast_to(size.to_numpy()[:, None], data.shape),
                      index=data.index, columns=data.columns).where(data.notna())
    dx = sx - sx.groupby(group).transform('mean')
    dy = data - data.groupby(group).transform('mean')
    slope = (dx * dy).sum() / dx.pow(2).sum().replace(0, np.nan)
    residual = dy - dx * slope.fillna(0)
    z = (residual - residual.mean()) / residual.std(ddof=0).replace(0, 1)
    return z.astype('float32')


def partial_alpha(bars: torch.Tensor) -> torch.Tensor:
    """Only valid windows contribute. The padding values never enter a retained statistic."""
    if bars.shape[1:] != (61, 6):
        raise ValueError('Expected 61 adjusted bars per security')
    valid = torch.isfinite(bars).all(-1) & (bars > 0).all(-1)
    values = alpha158(bars.masked_fill(~valid.unsqueeze(-1), 1.))[:, 0]
    values[~valid[:, -1]] = torch.nan
    for i, window in enumerate((5, 10, 20, 30, 60)):
        values[~valid[:, -window-1:].all(1), 13+i::5] = torch.nan
    return values


def _alpha(date: int, ids: pd.Index, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    if DB.path('exposure', 'alpha158', date).is_file():
        secid, values = read_alpha158_day(date)
        saved = pd.DataFrame(values, index=secid, columns=ALPHA158)
    else:
        saved = pd.DataFrame(columns=list(ALPHA158), dtype=np.float32)
    missing = ids.difference(saved.index)
    if len(missing):
        raw = np.stack([panel[col].loc[:, missing].tail(61).to_numpy(dtype=np.float32)
                        for col in COLUMNS['htpv1']], axis=-1)
        extra = partial_alpha(torch.from_numpy(raw.transpose(1, 0, 2))).numpy()
        saved = pd.concat([saved, pd.DataFrame(extra, index=missing, columns=ALPHA158)])
    return saved.reindex(ids)


def _aggregate(panel: dict[str, pd.DataFrame], width: int) -> pd.DataFrame:
    # Anchor each trailing candle at the preceding close. No overlapping candles in a sequence.
    op, close, high, low, _, vol = (panel[k].tail(width) for k in COLUMNS['htpv1'])
    ref = panel['close'].iloc[-width - 1].combine_first(op.bfill().iloc[0])
    volume = vol.sum(min_count=1)
    return pd.DataFrame({
        'open': op.bfill().iloc[0] / ref - 1, 'close': close.iloc[-1] / ref - 1,
        'high': high.max() / ref - 1, 'low': low.min() / ref - 1,
        'vwap': panel['cash'].tail(width).sum(min_count=1) / volume / ref - 1,
        'volume': volume / (width * panel['volume'].tail(max(width, 60)).mean()),
    })


def _year(days: list[int]) -> dict[str, pd.DataFrame]:
    first = CALENDAR.td(days[0], -479).as_int()
    dates = CALENDAR.range(first, days[-1])
    quotes = DB.loads('trade', 'day', dates=dates, use_alt=True, vb_level='never')
    if quotes.empty or set(dates) - set(quotes.date):
        raise FileNotFoundError(f'Incomplete day bars including warmup {first}..{days[-1]}')
    if quotes.duplicated(['date', 'secid']).any():
        raise ValueError('Duplicate daily bars')
    adj = quotes.adjfactor.astype(float)
    missing = adj.isna()
    if missing.any():
        gaps = quotes.loc[missing, ['secid', *_PRICES]]
        priced = gaps[list(_PRICES)].replace(np.inf, np.nan).gt(0).any(axis=1)
        if priced.any():
            history = quotes.secid.isin(gaps.secid[priced])
            history.loc[missing] = priced
            adj.loc[history] = effective_factors(quotes.loc[history, ['secid', 'date', 'adjfactor']])
    adj = adj.where(np.isfinite(adj) & adj.gt(0))
    quotes['cash'] = quotes.amount * 1000.
    quotes['volume'] = quotes.volume * 1000. / adj
    quotes[list(_PRICES)] = quotes[list(_PRICES)].mul(adj, axis=0)
    quotes = quotes.set_index(['date', 'secid'])
    fields = [*_PRICES, 'volume', 'cash', 'turn_fl']
    return {k: quotes[k].unstack().reindex(dates) for k in fields}


def read_panel(key: str, date: int) -> pd.DataFrame:
    frame = DB.load('exposure', key, date, vb_level='never')
    if frame.empty:
        raise FileNotFoundError(f'Missing {key} at {date}. Run DataAPI.prepare_ht_master for this range.')
    if tuple(frame.columns) != ('secid', *COLUMNS[key]) or not frame.secid.is_unique:
        raise ValueError(f'Invalid {key} schema or duplicate securities at {date}')
    frame = frame.set_index('secid')
    values = frame.to_numpy()
    if values.dtype != np.float32 or np.isinf(values).any() or (values == MISSING).any():
        raise ValueError(f'Invalid {key} values at {date}')
    return frame


def _needed(key: str, date: int, overwrite: bool) -> bool:
    if overwrite or not DB.path('exposure', key, date).exists():
        return True
    read_panel(key, date)
    return False


def _source(key: str, date: int, src: str = 'trade') -> pd.DataFrame:
    source = DB.load(src, key, date, use_alt=src == 'trade', vb_level='never')
    if source.empty:
        raise FileNotFoundError(f'Missing {src}/{key} at {date}')
    if not source.secid.is_unique:
        raise ValueError(f'Duplicate {key} at {date}')
    return source.set_index('secid')


def calculate_panels(todo: dict[int, list[str]]) -> Iterator[tuple[int, str, pd.DataFrame]]:
    """Yield cleaned panels for an ordered batch, leaving persistence to the caller."""
    if not todo:
        return
    year = _year(list(todo)) if any(k != 'htmf93' for v in todo.values() for k in v) else {}
    fdays = [d for d in todo if 'htf64' in todo[d]]
    estimates = revisions(fdays) if fdays else {}
    for date, pending in todo.items():
        day = _source('day', date)
        ids = day.index[day.close.gt(0) & day.volume.gt(0)].sort_values()
        risk = _source('tushare_cne5_exp', date, 'models')
        panel = {k: v.loc[:date].tail(480) for k, v in year.items()}
        alpha = _alpha(date, ids, panel) if {'htf64', 'hta158'}.intersection(pending) else None
        for key in pending:
            if key == 'htmf93':
                minute = DB.load_pl('trade', 'min', date, use_alt=True, vb_level='never')
                if minute.is_empty():
                    Logger.warning(f'HTM {date}: minute flow unavailable, retaining daily observations')
                raw = money_flow(_source('day_moneyflow', date), _source('day_val', date), minute, day)
            elif key == 'htf64':
                assert alpha is not None
                financial = accounts(date, _source('day_val', date), estimates[date])
                raw = pd.concat([financial, technical(panel, alpha)], axis=1)
            elif key == 'hta158':
                assert alpha is not None
                raw = alpha
            else:
                raw = _aggregate(panel, int(key.removeprefix('htpv')))
            frame = clean(raw.reindex(index=ids, columns=list(COLUMNS[key])), risk)
            if not frame.notna().any().any():
                raise ValueError(f'No usable {key} at {date}')
            yield date, key, frame.rename_axis('secid').reset_index()


def _build(days: list[int], keys: list[str], overwrite: bool) -> int:
    todo = {d: [k for k in keys if _needed(k, d, overwrite)] for d in days}
    todo = {d: missing for d, missing in todo.items() if missing}
    count = 0
    for date, key, frame in calculate_panels(todo):
        with output_lock(DB.path('exposure', key, date)):
            if overwrite or not DB.path('exposure', key, date).exists():
                if not DB.save(frame, 'exposure', key, date, vb_level='never'):
                    raise OSError(f'Cannot save {key} at {date}')
                count += 1
        if key == todo[date][-1] and (date == days[-1] or count % 20 == 0):
            Logger.stdout(f'HTM through {date}, {count} panels written this year')
    return count


def prepare(start: int = 0, end: int = 0, *, datasets: str = 'all', overwrite: bool = False) -> int:
    """Build annual batches manually. With no start date only examine the last 20 sessions."""
    keys = list(COLUMNS) if datasets == 'all' else list(dict.fromkeys(datasets.split('+')))
    if not keys or set(keys) - COLUMNS.keys():
        raise ValueError(f'Expected all or + separated keys from {tuple(COLUMNS)}')
    last = int(DB.max_date('trade', 'day', use_alt=True))
    end = end or last
    start = start or CALENDAR.td(end, -19).as_int()
    if not 20100101 <= start <= end <= last:
        raise ValueError(f'Expected 20100101 <= start <= end <= {last}')
    dates = CALENDAR.range(start, end).tolist()
    return sum(_build(list(group), keys, overwrite) for _, group in groupby(dates, lambda d: d // 10000))
