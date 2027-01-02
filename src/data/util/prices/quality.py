"""Read-only adjustment-factor diagnostics for the daily download. Never infer corrections."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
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
from .factors import effective_factors

__all__ = ['Finding', 'detect', 'daily_review', 'quote_published', 'inspect_date']

_updates: ContextVar[set[int] | None] = ContextVar('adjfactor_updates', default=None)
_LISTING_SESSIONS = 10
_TOLERANCE = .001


class _ReturnCheck(TypedDict):
    signal: str
    up_limit: float | None
    down_limit: float | None
    outside_limits: list[str]
    deviation_pp: float | None
    close: float | None
    projected_return: float | None
    published_return: float | None
    reference_return: float | None
    reported_return: float | None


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
    return_check: NotRequired[_ReturnCheck]


def _number(x: float) -> float | None:
    return float(x) if pd.notna(x) and isfinite(x) else None


def _mapped(frame: pd.DataFrame) -> pd.DataFrame:
    mapped = frame.assign(raw=frame.secid, secid=DB.secid2secid(frame.secid)).set_index('secid')
    if not mapped.index.is_unique:
        raise ValueError('Duplicate mapped quote')
    return mapped


def _published_pair(date: int) -> pd.DataFrame:
    """Read the stored closes only. A diagnostic must never ensure or rebuild prices."""
    days = CALENDAR.trailing(date, 2)
    if len(days) != 2 or days[-1] != date:
        raise ValueError('missing adjacent trading sessions')
    pair = {}
    for key, day in zip(('previous', 'current'), days, strict=True):
        frame = DB.load('trade', 'adjprice', int(day), missing_ok=False, vb_level='never')
        if frame.empty or frame.secid.duplicated().any():
            raise ValueError(f'empty or ambiguous adjprice {day}')
        pair[key] = frame.set_index('secid').close.astype(float)
    return pd.DataFrame(pair)


def _limits(date: int) -> pd.DataFrame:
    """Use the per-security limits as published, including historical rule changes."""
    frame = DB.load('trade', 'day_limit', date, missing_ok=False, vb_level='never')
    if frame.empty:
        raise ValueError('empty day_limit')
    # An ambiguous key must not invalidate the other stocks on the same day.
    unique = frame.loc[~frame.secid.duplicated(keep=False)]
    return unique.set_index('secid')[['up_limit', 'down_limit']].apply(pd.to_numeric, errors='coerce')


def _traded(frame: pd.DataFrame) -> pd.Series:
    active = frame.status.eq(1) if 'status' in frame else pd.Series(True, index=frame.index)
    return active & frame.volume.gt(0) if 'volume' in frame else active


def _return_checks(cur: pd.DataFrame, prior: pd.DataFrame, published: pd.DataFrame | None,
                   limits: pd.DataFrame | None) -> dict[int, _ReturnCheck]:
    """Compare returns on ordinary sessions and check price bands independently."""
    if 'gap_sessions' not in prior or 'established' not in prior:
        return {}
    eligible = prior.established.eq(True) & prior.gap_sessions.eq(0) & _traded(cur) & _traded(prior)
    close = cur.close.astype(float)
    preclose = cur.preclose.astype(float)
    # Only adjacent, established quotes are compared. Resolve a missing prior
    # from its own history first, then carry to today without mutating raw evidence.
    pf = prior.adjfactor.astype(float).copy()
    need = eligible & pf.isna()
    if need.any():
        pf.loc[need] = effective_factors(prior.loc[need].reset_index()).to_numpy()
    current = close * cur.adjfactor.astype(float).fillna(pf)
    previous = prior.close.astype(float) * pf
    projected = (current / previous - 1).where(current.gt(0) & previous.gt(0))
    reference = (close / preclose - 1).where(close.gt(0) & preclose.gt(0))
    reported = cur.pctchange.astype(float) / 100 if 'pctchange' in cur else pd.Series(np.nan, index=cur.index)
    stored = pd.Series(np.nan, index=cur.index)
    if published is not None:
        pair = published.reindex(cur.index)
        stored = (pair.current / pair.previous - 1).where(pair.previous.gt(0) & pair.current.gt(0))
    upper = lower = pd.Series(np.nan, index=cur.index)
    if limits is not None:
        bands = limits.reindex(cur.index)
        upper, lower = bands.up_limit.astype(float), bands.down_limit.astype(float)
        # The feed uses very large upper prices with a zero or one-cent floor on unrestricted days.
        eligible &= ~(upper.ge(99999) & lower.le(.01))
    ordinary = upper.gt(preclose) & lower.lt(preclose) & lower.gt(0) & upper.lt(99999)
    upper, lower = upper.where(ordinary), lower.where(ordinary)
    # Compare prices in the unadjusted share basis. Allow half a tick and factor rounding.
    implied_margin = (preclose * _TOLERANCE).clip(lower=.005)
    breaches = pd.DataFrame({'close': close.gt(upper + .005) | close.lt(lower - .005)})
    for name, series in [('reported', reported), ('projected', projected), ('published', stored)]:
        implied = preclose * (1 + series)
        margin = .005 + preclose * .0000005 if name == 'reported' else implied_margin
        breaches[name] = implied.gt(upper + margin) | implied.lt(lower - margin)
    signal = pd.Series('', index=cur.index)
    signal[breaches.any(axis=1)] = 'price_limit_breach'
    tolerance = _TOLERANCE + 1e-12
    signal[(projected - reported).abs().gt(tolerance) | (stored - reported).abs().gt(tolerance)] = 'return_deviation'
    signal[(reference - reported).abs().gt(tolerance)] = 'quote_mismatch'
    signal[(projected - reference).abs().gt(tolerance)] = 'factor_discontinuity'
    if published is not None:
        signal[(stored - projected).abs().gt(tolerance) | ~np.isfinite(stored)] = 'adjprice_mismatch'
    signal[~np.isfinite(reference) | ~np.isfinite(reported) | ~np.isfinite(projected)] = 'return_input_missing'
    if limits is not None:
        signal[~ordinary & signal.eq('')] = 'limit_unavailable'
    measure = stored if published is not None else projected
    candidates = pd.DataFrame(dict(signal=signal, projected=projected, stored=stored, reference=reference,
                                   reported=reported, close=close, upper=upper, lower=lower,
                                   deviation=(measure - reported) * 100))
    result: dict[int, _ReturnCheck] = {}
    flagged = eligible & signal.ne('')
    detail = candidates.loc[flagged].join(breaches.loc[flagged].add_prefix('outside_'))
    for row in detail.reset_index().to_dict('records'):
        sid = int(row['secid'])
        outside = [name for name in ('close', 'reported', 'projected', 'published') if row[f'outside_{name}']]
        result[sid] = _ReturnCheck(
            signal=row['signal'], close=_number(row['close']), projected_return=_number(row['projected']),
            published_return=_number(row['stored']), reference_return=_number(row['reference']),
            reported_return=_number(row['reported']), deviation_pp=_number(row['deviation']),
            up_limit=_number(row['upper']), down_limit=_number(row['lower']), outside_limits=outside)
    return result


def detect(today: pd.DataFrame, previous: pd.DataFrame, actions: dict[int, int], *,
           history: dict[int, tuple[int, Finding]] | None = None,
           published: pd.DataFrame | None = None, limits: pd.DataFrame | None = None) -> list[Finding]:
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
    checks = _return_checks(cur, prior, published, limits)
    for sid, check in checks.items():
        if not reason.at[sid]:
            reason.at[sid] = check['signal']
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
        if sid in checks:
            rows[-1]['return_check'] = checks[sid]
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
    previous_days = dates[dates < date]
    established = starts.le(previous_days[-_LISTING_SESSIONS]) if len(previous_days) >= _LISTING_SESSIONS else None
    for gap, day in enumerate(reversed(previous_days)):
        if need.empty:
            break
        raw = read_quotes(int(day))
        if raw.empty:
            raise ValueError(f'empty trade/day {day}')
        match = _mapped(raw)
        found = need.intersection(match.index)
        if not found.empty:
            fields = ['raw', 'adjfactor', 'close', *[name for name in ('status', 'volume') if name in match]]
            records = match.loc[found, fields].rename(columns={'raw': 'secid'})
            known = established.reindex(found, fill_value=False) if established is not None else False
            frames.append(records.assign(date=int(day), gap_sessions=gap, established=known).reset_index(drop=True))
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
    priority = [row for row in findings if 'return_check' in row]
    sample = ','.join(f"{row['secid']:06d}" for row in (priority or findings)[:8])
    outside = sum(bool(row['return_check']['outside_limits']) for row in priority if 'return_check' in row)
    summary = f'return_alerts={len(priority)} outside_limits={outside} ' if priority else ''
    Logger.warning(f'Adjfactor review {date} count={len(findings)} reasons={counts} '
                   f'{summary}sample={sample} evidence={path}', vb_level=0)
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


def inspect_date(date: int, *, failures: dict[int, list[str]] | None = None) -> list[Finding]:
    """A diagnostic failure must be visible without interrupting other downloads."""
    try:
        today = read_quotes(date)
        if today.empty:
            raise ValueError('empty trade/day')
        try:
            actions = _implemented(date)
        except Exception as exc:
            if failures is not None:
                failures.setdefault(date, []).append(f'dividend/{type(exc).__name__}')
            Logger.warning(f'Adjfactor dividend check incomplete {date} ({type(exc).__name__}: {exc})', vb_level=0)
            actions = {}
        root = PATH.rslt_custom / 'adjfactor_governance' / 'alerts'
        try:
            history = _history(root, date)
        except Exception as exc:
            if failures is not None:
                failures.setdefault(date, []).append(f'history/{type(exc).__name__}')
            Logger.warning(f'Adjfactor history check incomplete {date} ({type(exc).__name__}: {exc})', vb_level=0)
            history = {}
        previous = _previous(date, today)
        published = None
        limits = None
        if 'gap_sessions' in previous:
            try:
                published = _published_pair(date)
            except Exception as exc:
                if failures is not None:
                    failures.setdefault(date, []).append(f'adjprice/{type(exc).__name__}')
                Logger.warning(f'Adjfactor adjprice check incomplete {date} ({type(exc).__name__}: {exc})', vb_level=0)
            try:
                limits = _limits(date)
            except Exception as exc:
                if failures is not None:
                    failures.setdefault(date, []).append(f'limit/{type(exc).__name__}')
                Logger.warning(f'Adjfactor limit check incomplete {date} ({type(exc).__name__}: {exc})', vb_level=0)
        rows = detect(today, previous, actions, history=history, published=published, limits=limits)
        _report(date, rows, root)
        return rows
    except Exception as exc:
        if failures is not None:
            failures.setdefault(date, []).append(f'quotes/{type(exc).__name__}')
        Logger.warning(f'Adjfactor check incomplete {date} ({type(exc).__name__}: {exc})', vb_level=0)
        return []


def quote_published(date: int) -> None:
    days = _updates.get()
    if days is not None:
        days.add(int(date))


@contextmanager
def daily_review(target: int | None, *, failures: dict[int, list[str]] | None = None,
                 review_history: Callable[[int, dict[int, list[Finding]]], None] | None = None) -> Iterator[None]:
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
            elif failures is not None and int(CALENDAR.td(target).as_int()) == target:
                failures.setdefault(target, []).append('quotes/missing')
        except Exception as exc:
            if failures is not None:
                failures.setdefault(target, []).append(f'target/{type(exc).__name__}')
            Logger.warning(f'Adjfactor target check incomplete {target} ({exc})', vb_level=0)
        findings = {day: inspect_date(day, failures=failures) for day in sorted(days) if day <= target}
        if review_history is not None:
            try:
                review_history(target, findings)
            except Exception as exc:
                Logger.warning(f'Adjfactor history unavailable {target} ({type(exc).__name__})', vb_level=0)
