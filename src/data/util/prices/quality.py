"""Read-only adjustment-factor diagnostics for the daily download. Never infer corrections."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np
import pandas as pd

from src.proj import CALENDAR, DB, Logger, PATH
from src.shared.file_ops import atomic_bytes
from .supplement import read_quotes

__all__ = ['Finding', 'detect', 'daily_review', 'quote_published', 'inspect_date']

_updates: ContextVar[set[int] | None] = ContextVar('adjfactor_updates', default=None)


class Finding(TypedDict):
    secid: int
    raw: int
    reason: str
    previous_date: int | None
    previous_factor: float | None
    factor: float | None
    last_close: float | None
    preclose: float | None
    residual: float | None
    implementation_date: int | None
    related_date: NotRequired[int]


def _number(x: float) -> float | None:
    return float(x) if pd.notna(x) and isfinite(x) else None


def _mapped(frame: pd.DataFrame) -> pd.DataFrame:
    mapped = frame.assign(raw=frame.secid, secid=DB.secid2secid(frame.secid)).set_index('secid')
    if not mapped.index.is_unique:
        raise ValueError('Duplicate mapped quote')
    return mapped


def detect(today: pd.DataFrame, previous: pd.DataFrame, actions: dict[int, int], *,
           history: dict[int, tuple[int, Finding]] | None = None) -> list[Finding]:
    """Compare physical rows to the last actual quote. Inputs contain no supplement values."""
    cur = _mapped(today).sort_index()
    prior = _mapped(previous).reindex(cur.index)
    f = cur.adjfactor.astype(float)
    pf = prior.adjfactor.astype(float)
    p = cur.preclose.astype(float)
    c = prior.close.astype(float)
    valid = f.gt(0) & f.lt(np.inf)
    comparable = valid & pf.gt(0) & pf.lt(np.inf) & p.gt(0) & p.lt(np.inf) & c.gt(0) & c.lt(np.inf)
    with np.errstate(divide='ignore', invalid='ignore'):
        residual = (p * f / (c * pf) - 1).where(comparable)
    action = pd.Series(cur.index.isin(actions), index=cur.index)
    stable = comparable & p.eq(c) & ~action & f.ne(pf)
    large = stable & residual.abs().gt(.01)
    # Count within each source cohort, not across the whole market. Exclude
    # broad rounding-only revisions from the concentrated-change expansion.
    cohort = cur.index.to_numpy(dtype=int) // 1000 == 920
    count = large.groupby(cohort).transform('sum')
    changed = stable.groupby(cohort).transform('sum')
    cluster = stable & (count >= 10) & (5 * count >= changed)
    reason = pd.Series('', index=cur.index)
    reason[cluster] = 'cluster'
    reason[large] = 'scale_break'
    reason[comparable & p.ne(c) & residual.abs().gt(.001)] = 'reference_mismatch'
    reason[comparable & f.eq(1) & pf.ne(1)] = 'reset_to_one'
    reason[comparable & action & residual.abs().gt(.001)] = 'action_mismatch'
    reason[comparable & action & p.ne(c) & f.eq(pf)] = 'delayed_adjustment'
    reason[~valid] = 'invalid'
    reason[f.isna()] = 'missing'
    reason[f.isna() & action] = 'missing_on_action'
    related: dict[int, int] = {}
    if history:
        for sid in stable.index[stable & stable.index.isin(history)]:
            at, prior_issue = history[int(sid)]
            old = prior_issue['factor']
            delta = prior_issue['residual']
            if old is None or delta is None or old != pf[sid] or prior_issue['reason'] in (
                    'possible_recovery', 'possible_catchup'):
                continue
            if prior_issue['previous_factor'] == f[sid] and prior_issue['last_close'] == prior_issue['preclose']:
                reason.loc[sid] = 'possible_recovery'
            elif (prior_issue['reason'] in ('delayed_adjustment', 'action_mismatch', 'reference_mismatch')
                  and abs((1 + delta) * (1 + residual[sid]) - 1) < min(.001, abs(delta) / 10)):
                reason.loc[sid] = 'possible_catchup'
            else:
                continue
            related[int(sid)] = at
    rows: list[Finding] = []
    report = pd.DataFrame(dict(raw=cur.raw, reason=reason, date=prior.date, pf=pf, factor=f,
                               last_close=c, preclose=p, residual=residual))
    for row in report.loc[reason.ne('')].reset_index().to_dict('records'):
        sid = int(row['secid'])
        rows.append(Finding(
            secid=sid, raw=int(row['raw']), reason=row['reason'],
            previous_date=int(row['date']) if pd.notna(row['date']) else None,
            previous_factor=_number(row['pf']), factor=_number(row['factor']),
            last_close=_number(row['last_close']), preclose=_number(row['preclose']),
            residual=_number(row['residual']), implementation_date=actions.get(sid),
        ))
        if sid in related:
            rows[-1]['related_date'] = related[sid]
    return rows


def _implemented(date: int) -> dict[int, int]:
    """Use published implementation dates only, never the announcement of a proposal."""
    result: dict[int, int] = {}
    for period in DB.dates('financial', 'dividend', start=date - 20000, end=date):
        frame = DB.load('financial', 'dividend', int(period), vb_level='never')
        if frame.empty:
            continue
        ex = pd.to_numeric(frame.ex_date, errors='coerce')
        ann = pd.to_numeric(frame.imp_ann_date, errors='coerce')
        mask = frame.div_proc.eq('实施') & ex.eq(date) & ann.gt(0) & ann.lt(date)
        for code, day in zip(frame.secid[mask], ann[mask]):
            result[int(code)] = max(int(day), result.get(int(code), 0))
    return result


def _previous(date: int, today: pd.DataFrame) -> pd.DataFrame:
    """Stop at the most recent actual quote, never bridge a new listing."""
    dates = CALENDAR.trailing(date, 121)
    current = _mapped(today)
    desc = DB.load('information', 'description', vb_level='never')
    if desc.empty:
        raise ValueError('missing listing intervals')
    starts = desc.loc[desc.list_dt.le(date)].groupby('secid').list_dt.max()
    need = current.index[~current.index.isin(starts.index[starts.eq(date)])]
    frames: list[pd.DataFrame] = []
    for day in reversed(dates[dates < date]):
        if need.empty:
            break
        raw = read_quotes(int(day))
        if raw.empty:
            raise ValueError(f'empty trade/day {day}')
        match = _mapped(raw)
        found = need.intersection(match.index)
        if not found.empty:
            records = match.loc[found, ['raw', 'adjfactor', 'close']].rename(columns={'raw': 'secid'})
            frames.append(records.assign(date=int(day)).reset_index(drop=True))
            need = need.difference(found)
        if not need.empty:
            need = need[starts.reindex(need).lt(day).to_numpy()]
    if not frames:
        return pd.DataFrame(columns=['date', 'secid', 'close', 'adjfactor'])
    return pd.concat(frames, ignore_index=True)


def _report(date: int, findings: list[Finding], root: Path) -> None:
    if not findings:
        return
    payload = json.dumps(dict(date=date, findings=findings), allow_nan=False, sort_keys=True).encode()
    digest = sha256(payload).hexdigest()
    path = root / str(date // 10000) / f'{date}-{digest}.json'
    counts = dict(sorted(Counter(row['reason'] for row in findings).items()))
    sample = ','.join(f"{row['secid']:06d}" for row in findings[:8])
    Logger.warning(f'Adjfactor review {date} count={len(findings)} reasons={counts} '
                   f'sample={sample} evidence={path}', vb_level=0)
    try:
        atomic_bytes(path, payload, replace=False)
    except FileExistsError:
        if path.read_bytes() != payload:
            raise ValueError(f'Conflicting evidence at {path}') from None


def _history(root: Path, date: int) -> dict[int, tuple[int, Finding]]:
    """Use only earlier, unambiguous daily evidence. Never resolve an issue by inference."""
    paths: dict[int, list[Path]] = {}
    for year in (date // 10000 - 1, date // 10000):
        for path in (root / str(year)).glob('????????-*.json'):
            day = int(path.name[:8])
            if date - 10000 <= day < date:
                paths.setdefault(day, []).append(path)
    result: dict[int, tuple[int, Finding]] = {}
    for day, files in sorted(paths.items()):
        for path in files:
            payload = path.read_bytes()
            report = json.loads(payload)
            if day != report['date'] or sha256(payload).hexdigest() != path.stem[9:]:
                raise ValueError(f'Unexpected adjfactor evidence {path}')
            for finding in report['findings']:
                if len(files) == 1:
                    result[finding['secid']] = (day, finding)
                else:
                    result.pop(finding['secid'], None)
    return result


def inspect_date(date: int) -> None:
    """A diagnostic failure must be visible without interrupting other downloads."""
    try:
        today = read_quotes(date)
        if today.empty:
            raise ValueError('empty trade/day')
        try:
            actions = _implemented(date)
        except Exception as exc:
            Logger.warning(f'Adjfactor dividend check incomplete {date} ({type(exc).__name__}: {exc})', vb_level=0)
            actions = {}
        root = PATH.rslt_custom / 'adjfactor_governance' / 'alerts'
        try:
            history = _history(root, date)
        except Exception as exc:
            Logger.warning(f'Adjfactor history check incomplete {date} ({type(exc).__name__}: {exc})', vb_level=0)
            history = {}
        rows = detect(today, _previous(date, today), actions, history=history)
        _report(date, rows, root)
    except Exception as exc:
        Logger.warning(f'Adjfactor check incomplete {date} ({type(exc).__name__}: {exc})', vb_level=0)


def quote_published(date: int) -> None:
    days = _updates.get()
    if days is not None:
        days.add(int(date))


@contextmanager
def daily_review(target: int | None) -> Iterator[None]:
    """Collect changed quotes during core downloads and check after dividend downloads."""
    if target is None:
        yield
        return
    days: set[int] = set()
    token = _updates.set(days)
    try:
        yield
    finally:
        _updates.reset(token)
        try:
            if DB.path('trade', 'day', target).is_file():
                days.add(target)
        except OSError as exc:
            Logger.warning(f'Adjfactor target check incomplete {target} ({exc})', vb_level=0)
        for day in sorted(days):
            inspect_date(day)
