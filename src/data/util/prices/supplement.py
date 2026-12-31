"""Explicit, versioned adjfactor observations. Never patch a vendor partition or extrapolate a date."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from typing import Literal

import pandas as pd

from src.proj import DB, Load, PATH
from src.proj.db.io.snapshot import snapshot_read_path

__all__ = ['AdjfactorBook', 'Observation', 'ReviewResult', 'read_quotes', 'row_digest']


def _date(value: int) -> int:
    if type(value) is not int or len(str(value)) != 8:
        raise ValueError(f'Invalid adjfactor date {value}')
    datetime.strptime(str(value), '%Y%m%d')
    return value


def _positive(value: float) -> float:
    if type(value) not in (float, int) or not isfinite(value) or value <= 0:
        raise ValueError(f'Invalid adjfactor value {value}')
    return float(value)


def _digest(value: str) -> str:
    if len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('Invalid adjfactor evidence digest')
    return value


def row_digest(date: int, raw: int, secid: int, factor: float, preclose: float, close: float, status: float) -> str:
    """Stable even when an unrelated stock in the same partition changes."""
    fields = [str(raw), str(secid), str(date), *(float(v).hex() for v in (factor, preclose, close, status))]
    return sha256('|'.join(fields).encode('ascii')).hexdigest()


def read_quotes(date: int) -> pd.DataFrame:
    """Read the physical IDs before normalizing, honoring an active read snapshot."""
    path = snapshot_read_path(DB.path('trade', 'day', date))
    return Load.df(path, key_column=None, missing_ok=False)


@dataclass(frozen=True)
class Observation:
    case: str
    secid: int
    raw: int
    date: int
    original: float
    value: float
    digest: str
    recovery: int
    recovery_raw: int
    recovery_digest: str
    available: int
    revision: int
    state: Literal['pending', 'confirmed', 'withdrawn']
    prior: tuple[int, int, str] | None


@dataclass(frozen=True)
class ReviewResult:
    quotes: pd.DataFrame
    applied: tuple[int, ...]
    issues: dict[int, str]


class AdjfactorBook:
    """Pin a single immutable input version for a review or an isolated reader."""

    def __init__(self, path: Path | None = None):
        path = path or PATH.resource / 'default_data' / 'supplement' / 'adjfactor' / 'records.json'
        content = path.read_bytes()
        self.digest = sha256(content).hexdigest()
        data = json.loads(content)
        if data['schema'] != 1 or not data['source']:
            raise ValueError('Unknown adjfactor supplement')
        self.snapshot = _digest(data['snapshot'])
        self._by_date: dict[int, list[Observation]] = defaultdict(list)
        versions: dict[tuple[int, int], dict[int, int]] = defaultdict(dict)
        for case in data['cases']:
            evidence = case['evidence']
            available = _date(case['available_from'])
            recovery = _date(evidence['recovery'])
            observed = _positive(evidence['recovery_factor'])
            revision, state = case['revision'], case['status']
            if (not case['case'] or not case['rows'] or available <= recovery
                    or type(revision) is not int or revision < 1
                    or state not in ('pending', 'confirmed', 'withdrawn')):
                raise ValueError(f"Invalid adjfactor review {case['case']}")
            if state != 'pending':
                decision = case['decision']
                if not decision or not decision['reviewer'] or not decision['basis']:
                    raise ValueError('Missing adjfactor review decision')
                available = max(available, _date(decision['approved_from']))
            for code in (case['secid'], case['raw_secid'], evidence['recovery_raw']):
                if type(code) is not int or not 0 < code < 1000000:
                    raise ValueError('Invalid security ID')
            first = min(_date(r['trade_date']) for r in case['rows'])
            prior = None
            if state == 'confirmed':
                reviewed = datetime.fromisoformat(case['decision']['reviewed_at'])
                if reviewed.tzinfo is None or int(reviewed.strftime('%Y%m%d')) >= available:
                    raise ValueError('Adjfactor approval must follow the dated review')
                prior_date = _date(evidence['prior_date'])
                prior_raw = evidence['prior_raw']
                if (not _date(evidence['list_dt']) <= prior_date < first
                        or type(prior_raw) is not int or not 0 < prior_raw < 1000000):
                    raise ValueError('Invalid prior listing or quote')
                prior = (prior_date, prior_raw, _digest(evidence['prior_digest']))
                if evidence['kind'] == 'B1' and (
                        _date(evidence['record_date']) != prior_date or _date(evidence['ex_date']) != first):
                    raise ValueError('Dividend dates do not match the reviewed interval')
            if evidence['kind'] == 'B1':
                if (not evidence['events'] or any(_date(event[0]) >= first for event in evidence['events'])
                        or _positive(evidence['prior_close']) == _positive(evidence['preclose'])):
                    raise ValueError('Missing contemporaneous dividend evidence')
            elif evidence['kind'] in ('A1', 'A2', 'A3'):
                if (observed != _positive(evidence['prior_factor'])
                        or _positive(evidence['prior_close']) != _positive(evidence['preclose'])):
                    raise ValueError('Unverified adjfactor round trip')
            else:
                raise ValueError('Unknown adjfactor evidence type')
            for row in case['rows']:
                date = _date(row['trade_date'])
                if row['value'] != observed or row['original'] == observed:
                    raise ValueError('Adjfactor candidate differs from its evidence or has no effect')
                history = versions[case['secid'], date]
                if date >= recovery or revision in history:
                    raise ValueError(f"Duplicate or out-of-bounds adjfactor {case['case']}/{date}")
                history[revision] = available
                self._by_date[date].append(Observation(
                    case['case'], case['secid'], case['raw_secid'], date, _positive(row['original']),
                    _positive(row['value']), _digest(row['digest']), recovery, evidence['recovery_raw'],
                    _digest(evidence['recovery_digest']), available, revision, state, prior))
        for history in versions.values():
            times = [history[k] for k in sorted(history)]
            if times != sorted(times):
                raise ValueError('Non-monotonic adjfactor revisions')

    def select(self, date: int, *, asof: int, preview: bool = False) -> dict[int, Observation]:
        """Pending data is visible only to a deliberately requested investigation."""
        if _date(asof) < _date(date):
            raise ValueError('Quotes are not yet visible')
        selected: dict[int, Observation] = {}
        for entry in self._by_date.get(date, ()):
            if entry.available > asof or (entry.state == 'pending' and not preview):
                continue
            if entry.secid not in selected or entry.revision > selected[entry.secid].revision:
                selected[entry.secid] = entry
        return {s: item for s, item in selected.items() if item.state != 'withdrawn'}

    def dates(self, *, asof: int) -> tuple[int, ...]:
        """Return only dates with a visible, confirmed supplement."""
        return tuple(d for d in sorted(self._by_date) if d <= asof and self.select(d, asof=asof))

    def read(self, date: int, *, asof: int, preview: bool = False) -> ReviewResult:
        """Only exact reviewed rows can differ. Return conflicts separately for quarantine."""
        selected = self.select(date, asof=asof, preview=preview)
        raw = read_quotes(date)
        mapped = DB.secid2secid(raw.secid)
        result = raw.assign(secid=mapped).reset_index(drop=True)
        if result.secid.duplicated().any():
            raise ValueError(f'Duplicate mapped quote at {date}')
        if not selected:
            return ReviewResult(result, (), {})
        controls: dict[int, pd.DataFrame] = {}
        applied: list[int] = []
        issues: dict[int, str] = {}
        for secid, entry in selected.items():
            positions = result.index[result.secid == secid]
            if len(positions) != 1:
                issues[secid] = 'missing_quote'
                continue
            pos = int(positions[0])
            row = raw.iloc[pos]
            if int(row.secid) != entry.raw:
                issues[secid] = 'identity_changed'
            elif row.adjfactor == entry.value:
                issues[secid] = 'vendor_converged'
            elif (row.adjfactor != entry.original or
                  row_digest(date, entry.raw, secid, row.adjfactor, row.preclose, row.close, row.status) != entry.digest):
                issues[secid] = 'source_changed'
            else:
                checks = [('recovery', entry.recovery, entry.recovery_raw, entry.recovery_digest)]
                if entry.prior is not None:
                    checks.append(('prior', *entry.prior))
                for label, day, code, digest in checks:
                    if day not in controls:
                        control = read_quotes(day)
                        controls[day] = control.assign(mapped=DB.secid2secid(control.secid))
                    control = controls[day]
                    match = control.loc[control.mapped == secid]
                    if len(match) != 1 or int(match.iloc[0].secid) != code:
                        issues[secid] = f'{label}_identity_changed'
                        break
                    ref = match.iloc[0]
                    if ((label == 'recovery' and ref.adjfactor != entry.value)
                            or row_digest(day, code, secid, ref.adjfactor, ref.preclose, ref.close, ref.status) != digest):
                        issues[secid] = f'{label}_changed'
                        break
                else:
                    result.at[pos, 'adjfactor'] = entry.value
                    applied.append(secid)
        return ReviewResult(result, tuple(applied), issues)
