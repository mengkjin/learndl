"""Bounded, evidence-only rechecks of Tushare factor history after daily return alerts."""
from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import time
from typing import TypedDict
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import portalocker

from src.data.util.prices.adjusted import PRICE_COLS
from src.data.util.prices.factors import HISTORY_START
from src.data.util.prices.trial import save_trial, vendor_prices
from src.data.util.prices.quality import Finding
from src.data.util.prices.supplement import read_quotes
from src.proj import CALENDAR, DB, Logger, MACHINE, PATH
from src.shared.file_ops import atomic_bytes, atomic_json

from .basic.core import TS

__all__ = ['review_history']

_LIMIT = 4
_INTERVAL = 4.0
_DEVIATION_PP = 0.1


class _Budget(TypedDict):
    day: str
    calls: int
    last: float


class _Deferred(Exception):
    """The next daily invocation can continue with the remaining windows."""


def _trigger(row: Finding) -> bool:
    # Eligibility (listing, halt and unrestricted sessions) belongs to the daily screen.
    check = row.get('return_check')
    if not check or check['reported_return'] is None:
        return False
    reported = check['reported_return']
    return any(value is not None and abs(value - reported) * 100 > _DEVIATION_PP + 1e-10
               for value in (check['projected_return'], check['published_return']))


def _code(sid: int) -> str:
    if 0 < sid < 400000:
        exchange = 'SZ'
    elif 600000 <= sid < 700000:
        exchange = 'SH'
    elif 920000 <= sid < 930000:
        exchange = 'BJ'
    else:
        raise ValueError('Unsupported equity identifier')
    return f'{sid:06d}.{exchange}'


def _listing(sid: int, day: int) -> int:
    desc = DB.load('information', 'description', missing_ok=False, vb_level='never')
    active = desc.loc[desc.secid.eq(sid) & desc.list_dt.gt(0) & desc.list_dt.le(day)
                      & (desc.delist_dt.fillna(0).le(0) | desc.delist_dt.gt(day))]
    if len(active) != 1:
        raise ValueError('Ambiguous listing interval')
    return int(active.list_dt.item())


def _reserve(root: Path) -> None:
    path = root / 'budget.json'
    today = datetime.now(ZoneInfo('Asia/Shanghai')).date().isoformat()
    budget: _Budget = json.loads(path.read_bytes()) if path.exists() else _Budget(day=today, calls=0, last=0.)
    if budget['day'] != today:
        budget.update(day=today, calls=0)
    if budget['calls'] >= _LIMIT:
        raise _Deferred
    time.sleep(max(0., min(_INTERVAL, budget['last'] + _INTERVAL - time.time())))
    budget.update(calls=budget['calls'] + 1, last=time.time())
    atomic_json(path, budget)


def _windows(first: int, end: int) -> Iterator[tuple[int, int]]:
    # Even a full 15 years of calendar days fits below the 6,000-row response cap.
    while end >= first:
        start = max(first, (end // 10000 - 14) * 10000 + 101)
        yield start, end
        end = (start // 10000 - 1) * 10000 + 1231


def _validated(frame: pd.DataFrame, code: str, start: int, end: int) -> pd.Series:
    if frame.empty or len(frame) >= 6000 or not frame.ts_code.eq(code).all():
        raise ValueError('Empty, truncated or mismatched factor window')
    dates = pd.to_datetime(frame.trade_date.astype(str), format='%Y%m%d').dt.strftime('%Y%m%d').astype(int)
    values = frame.adj_factor.astype(float)
    if not dates.is_unique or not dates.between(start, end).all() or not (np.isfinite(values) & values.gt(0)).all():
        raise ValueError('Invalid factor observations')
    return pd.Series(values.to_numpy(), index=dates.to_numpy(), name='fresh').sort_index()


def _fetch(root: Path, folder: Path, code: str, first: int, end: int) -> pd.Series:
    pieces = []
    for lo, hi in _windows(first, end):
        path = folder / f'{lo}-{hi}.json'
        if not path.exists():
            _reserve(root)
            with TS.lock:
                frame = TS.api.adj_factor(ts_code=code, start_date=str(lo), end_date=str(hi),
                                          fields='ts_code,trade_date,adj_factor')
            _validated(frame, code, lo, hi)
            csv = frame.to_csv(index=False)
            atomic_json(path, dict(fetched=datetime.now(timezone.utc).isoformat(), data=csv,
                                   sha256=sha256(csv.encode()).hexdigest()))
        part = json.loads(path.read_bytes())
        raw = part['data'].encode()
        if sha256(raw).hexdigest() != part['sha256']:
            raise ValueError('Changed factor evidence')
        pieces.append(_validated(pd.read_csv(BytesIO(raw), float_precision='round_trip'), code, lo, hi))
    return pd.concat(pieces, verify_integrity=True).sort_index()


def _quotes(sid: int, first: int, end: int) -> pd.DataFrame:
    codes = {sid} | {int(k) for k, v in MACHINE.dfdata.get('mapping/code/secid').items() if int(v) == sid}
    rows = []
    for day in CALENDAR.range(first, end, until_today=False):
        frame = read_quotes(int(day))
        if frame.empty:
            raise ValueError(f'Empty daily partition {day}')
        match = frame.loc[frame.secid.isin(codes)]
        if match.empty:
            continue
        if len(match) != 1 or DB.secid2secid(match.secid).item() != sid:
            raise ValueError(f'Ambiguous quote identity at {day}')
        x = match.iloc[0]
        rows.append((int(day), int(x.secid), x.adjfactor, x.preclose, x.pctchange, *(x[c] for c in PRICE_COLS)))
    if not rows or rows[-1][0] != end:
        raise ValueError('Missing alert quote')
    return pd.DataFrame(rows, columns=['date', 'raw', 'original', 'preclose', 'pctchange', *PRICE_COLS]).set_index('date')


def _compare(quotes: pd.DataFrame, fresh: pd.Series, prior: pd.Series | None) -> tuple[pd.DataFrame, dict]:
    """Compare whole versions and the one-day splice, never infer a replacement value."""
    f = quotes.join(fresh.rename('fresh'), validate='one_to_one')
    f['effective'] = f.original.where(f.original.gt(0) & np.isfinite(f.original)).ffill().fillna(1.)
    f['only_last'] = f.effective.copy()
    f.loc[f.index[-1], 'only_last'] = f.fresh.iloc[-1]
    for name in ('effective', 'fresh', 'only_last'):
        prices = f.close * f[name]
        f[name + '_gap_pp'] = prices.pct_change(fill_method=None) * 100 - f.pctchange
    f['archived'] = prior.reindex(f.index) if prior is not None else np.nan
    f['archive_changed'] = f.archived.notna() & f.fresh.notna() & f.archived.ne(f.fresh)
    f['different'] = f.fresh.notna() & f.original.ne(f.fresh)
    f['scale_shift'] = f.fresh.notna() & (f.fresh / f.effective - 1).abs().gt(.001 + 1e-12)
    delta = f.fresh_gap_pp - f.effective_gap_pp
    f['return_changed'] = delta.abs().gt(_DEVIATION_PP + 1e-10)
    f['new_deviation'] = (f.fresh_gap_pp.abs().gt(_DEVIATION_PP + 1e-10)
                          & f.effective_gap_pp.abs().le(_DEVIATION_PP + 1e-10))
    earlier = f.iloc[:-1]
    changed = earlier.index[earlier.different]
    invalid = f.original.notna() & (~np.isfinite(f.original) | f.original.le(0))
    if (invalid.any() or f.fresh.isna().any() or len(f) < 2 or
            not np.isfinite(f.fresh_gap_pp.iloc[1:]).all() or not np.isfinite(f.effective_gap_pp.iloc[1:]).all()):
        pattern = 'incomplete'
    elif earlier.scale_shift.any() or earlier.return_changed.any():
        pattern = 'historical_and_latest' if f.different.iloc[-1] else 'historical'
    elif f.different.iloc[-1]:
        pattern = 'latest_with_history_drift' if len(changed) else 'latest_only'
    else:
        pattern = 'history_drift' if len(changed) else 'same_factors'
    gaps = {k: float(f[k].iloc[-1]) if np.isfinite(f[k].iloc[-1]) else None
            for k in ('effective_gap_pp', 'fresh_gap_pp', 'only_last_gap_pp')}
    summary = dict(pattern=pattern, quotes=len(f), historical_rows=len(changed),
                   invalid=int(invalid.sum()), vendor_without_quote=len(fresh.index.difference(f.index)),
                   first=int(changed[0]) if len(changed) else None, last=int(changed[-1]) if len(changed) else None,
                   historical_scale_rows=int(earlier.scale_shift.sum()), missing=int(f.fresh.isna().sum()),
                   archived_overlap=int((f.archived.notna() & f.fresh.notna()).sum()),
                   archive_changes=int(f.archive_changed.sum()), return_changes=int(f.return_changed.sum()),
                   new_deviations=int(f.new_deviation.sum()), latest_changed=bool(f.different.iloc[-1]), **gaps)
    return f, summary


def _archive(folder: Path, day: int, series: pd.Series) -> Path:
    payload = series.sort_index().rename('factor').to_csv(index_label='date').encode()
    path = folder / f'{day}-{sha256(payload).hexdigest()}.csv'
    if not path.exists():
        atomic_bytes(path, payload, replace=False)
    if path.read_bytes() != payload:
        raise ValueError('Conflicting factor archive')
    return path


def _prior(folder: Path, day: int) -> tuple[Path | None, pd.Series | None]:
    previous = sorted(p for p in folder.glob('????????-*.csv') if int(p.name[:8]) < day)
    if not previous:
        return None, None
    path = previous[-1]
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != path.stem[9:]:
        raise ValueError('Changed comparison archive')
    return path, pd.read_csv(BytesIO(raw), index_col='date', float_precision='round_trip').factor


def _folder(root: Path, day: int, alert: Finding) -> Path:
    base = root / 'reviews' / str(day) / _code(alert['secid'])
    summary = base / 'summary.json'
    if summary.exists() and json.loads(summary.read_bytes())['alert'] != alert:
        version = sha256(json.dumps(alert, sort_keys=True, allow_nan=False).encode()).hexdigest()
        return base / 'versions' / version
    return base


def _review(root: Path, day: int, sid: int, alert: Finding) -> None:
    code = _code(sid)
    listing = _listing(sid, day)
    first = max(HISTORY_START, listing)
    folder = _folder(root, day, alert)
    archive = root / 'archives' / code / str(listing)
    fresh = _fetch(root, folder, code, first, day)
    previous, prior = _prior(archive, day)
    detail, summary = _compare(_quotes(sid, first, day), fresh, prior)
    summary.update(trial=None, trial_rows=0, carry_rows=0, last_fresh_close=None)
    if summary['pattern'] != 'incomplete' and {'raw', *PRICE_COLS} <= set(detail):
        sessions = CALENDAR.range(int(detail.index[0]), day, until_today=False)
        trial = vendor_prices(detail, sessions)
        summary.update(trial=save_trial(folder, trial), trial_rows=len(trial),
                       carry_rows=int(trial.carry.sum()), last_fresh_factor=float(detail.fresh.iloc[-1]),
                       last_fresh_close=float(trial.fresh_close.iloc[-1]))
    current = _archive(archive, day, fresh)
    payload = detail.to_csv(index_label='date').encode()
    atomic_bytes(folder / 'comparison.csv', payload)
    summary.update(alert=alert, snapshot=current.name, previous=previous.name if previous else None,
                   code=code, listing=listing, through=day, sha256=sha256(payload).hexdigest())
    atomic_json(folder / 'summary.json', summary)
    Logger.warning(f"Adjfactor history {day} {code} pattern={summary['pattern']} latest_changed={summary['latest_changed']} "
                   f"earlier={summary['historical_rows']} range={summary['first']}..{summary['last']} "
                   f"archive_overlap={summary['archived_overlap']} archive_changes={summary['archive_changes']} "
                   f"only_last_gap_pp={summary['only_last_gap_pp']} fresh_gap_pp={summary['fresh_gap_pp']} "
                   f"new_deviations={summary['new_deviations']} evidence={folder}", vb_level=0)


def review_history(target: int, findings: dict[int, list[Finding]]) -> None:
    """Drain bounded work only during a real server daily download. Never change production inputs."""
    if not MACHINE.platform_server:
        return
    root = PATH.rslt_custom / 'adjfactor_governance' / 'factor_history'
    pending = root / 'pending'
    has_alert = any(day <= target and any(_trigger(row) for row in rows) for day, rows in findings.items())
    if not has_alert and not any(pending.glob('*.json')):
        return
    root.mkdir(parents=True, exist_ok=True)
    with portalocker.Lock(str(root / 'review.lock'), mode='a', timeout=0):
        _drain(root, pending, target, findings)


def _drain(root: Path, pending: Path, target: int, findings: dict[int, list[Finding]]) -> None:
    for day, rows in findings.items():
        for row in rows:
            if day > target or not _trigger(row):
                continue
            sid = row['secid']
            job = pending / f'{day}-{sid}.json'
            failed = root / 'incomplete' / job.name
            if failed.is_file() and json.loads(failed.read_bytes())['alert'] == row:
                continue
            if job.exists() and json.loads(job.read_bytes())['alert'] == row:
                continue
            if not (_folder(root, day, row) / 'summary.json').exists():
                atomic_json(job, dict(day=day, sid=sid, alert=row))
    jobs = [p for p in pending.glob('*.json') if int(p.name.split('-')[0]) <= target]
    for job in sorted(jobs, key=lambda p: (not p.name.startswith(f'{target}-'), p.name))[:2]:
        item = json.loads(job.read_bytes())
        day, sid = int(item['day']), int(item['sid'])
        if day > target:
            continue
        try:
            if not (_folder(root, day, item['alert']) / 'summary.json').exists():
                _review(root, day, sid, item['alert'])
            job.unlink()
        except _Deferred:
            break
        except Exception as exc:
            Logger.warning(f'Adjfactor history incomplete {day} {sid} ({type(exc).__name__})', vb_level=0)
            attempts = item.get('attempts', 0) + 1
            if attempts >= 3:
                atomic_json(root / 'incomplete' / job.name, dict(item, attempts=attempts))
                job.unlink()
            else:
                atomic_json(job, dict(item, attempts=attempts))
    count = sum(1 for _ in pending.glob('*.json'))
    if count:
        Logger.warning(f'Adjfactor history pending={count} evidence={pending}', vb_level=0)
