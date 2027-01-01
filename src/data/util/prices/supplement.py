"""Explicit, versioned adjfactor observations. Never patch a vendor partition or extrapolate a date."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from typing import Literal

import pandas as pd

from src.proj import DB, PATH
from src.proj.db.io.dataframe import dfIOHandler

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


def _validate_equity_history(case: dict, recovery: int, factor: float) -> None:
    """Validate explicit historical rows backward from the fixed exit quote."""
    evidence = case['evidence']
    rows = case['rows']
    days = [_date(row['trade_date']) for row in rows]
    events = evidence['events']
    dates = [_date(event['date']) for event in events]
    payload = json.dumps(rows, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    _digest(evidence['quote_sha256'])
    _digest(evidence['vendor_sha256'])
    _digest(evidence['dividend_sha256'])
    if (case['status'] == 'pending' or evidence['recovery_raw'] != case['raw_secid']
            or len(days) != evidence['rows_count'] or days != sorted(set(days))
            or not _date(evidence['list_dt']) <= days[0] <= days[-1] < recovery
            or sha256(payload).hexdigest() != _digest(evidence['rows_sha256'])
            or not dates or dates != sorted(set(dates)) or dates[-1] != recovery):
        raise ValueError('Invalid equity history inventory')
    offsets = {day: pos for pos, day in enumerate(days)}
    offsets[recovery] = len(days)
    if dates[0] <= days[0] or any(day not in offsets for day in dates):
        raise ValueError('Incomplete equity history intervals')
    starts = [0, *(offsets[day] for day in dates[:-1])]
    for start, event in reversed(list(zip(starts, events, strict=True))):
        stop = offsets[event['date']]
        if (days[stop - 1] != _date(event['prior_date'])
                or not event['source'].startswith('https://')):
            raise ValueError('Incomplete equity history evidence')
        factor /= _positive(event['ratio'])
        if any(row['value'] != factor for row in rows[start:stop]):
            raise ValueError('Equity history differs from its reviewed anchor')


def row_digest(date: int, raw: int, secid: int, factor: float | None,
               preclose: float, close: float, status: float) -> str:
    """Stable even when an unrelated stock in the same partition changes."""
    factor = float('nan') if pd.isna(factor) else factor
    fields = [str(raw), str(secid), str(date), *(float(v).hex() for v in (factor, preclose, close, status))]
    return sha256('|'.join(fields).encode('ascii')).hexdigest()


def read_quotes(date: int, *, path: Path | None = None) -> pd.DataFrame:
    """Read the physical IDs before normalizing, honoring an active read snapshot."""
    # Load.df normalizes tickers before a caller's mapper. Use the same flat
    # table reader one layer earlier so evidence retains its physical code.
    return dfIOHandler.load_pandas(path or DB.path('trade', 'day', date), missing_ok=False)


@dataclass(frozen=True)
class Observation:
    case: str
    secid: int
    raw: int
    date: int
    original: float | None
    value: float
    digest: str
    recovery: int
    recovery_raw: int
    recovery_digest: str
    recovery_factor: float
    available: int
    revision: int
    state: Literal['pending', 'confirmed', 'withdrawn']
    prior: tuple[int, int, str] | None
    anchor: tuple[int, int, str] | None


@dataclass(frozen=True)
class ReviewResult:
    quotes: pd.DataFrame
    applied: tuple[int, ...]
    issues: dict[int, str]


class AdjfactorBook:
    """Pin a single immutable input version for a review or an isolated reader."""

    def __init__(self, path: Path | None = None, *, content: bytes | None = None):
        path = path or PATH.resource / 'default_data' / 'supplement' / 'adjfactor' / 'records.json'
        if content is None:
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
            kind = evidence['kind']
            available = _date(case['available_from'])
            recovery = _date(evidence['recovery'])
            recovery_factor = _positive(evidence['recovery_factor'])
            observed = recovery_factor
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
            anchor = None
            if state == 'confirmed':
                reviewed = datetime.fromisoformat(case['decision']['reviewed_at'])
                if reviewed.tzinfo is None or int(reviewed.strftime('%Y%m%d')) >= available:
                    raise ValueError('Adjfactor approval must follow the dated review')
                if kind != 'equity_history':
                    prior_date = _date(evidence['prior_date'])
                    prior_raw = evidence['prior_raw']
                    if (not _date(evidence['list_dt']) <= prior_date < first
                            or type(prior_raw) is not int or not 0 < prior_raw < 1000000):
                        raise ValueError('Invalid prior listing or quote')
                    prior = (prior_date, prior_raw, _digest(evidence['prior_digest']))
                    if kind == 'B1' and (
                            _date(evidence['record_date']) != prior_date or _date(evidence['ex_date']) != first):
                        raise ValueError('Dividend dates do not match the reviewed interval')
            if kind in ('B2', 'M'):
                notice = evidence['implementation']
                published = _date(notice['day'])
                controls = [_date(d) for d in evidence['corroboration']]
                if (not notice['title'] or not notice['url'] or published >= first
                        or _positive(evidence['prior_close']) == _positive(evidence['preclose'])
                        or len(controls) != 2 or not recovery < controls[0] < controls[1] < _date(case['available_from'])):
                    raise ValueError('Incomplete adjustment evidence')
                previous = _date(evidence['prior_date'])
                action = evidence['action']
                if kind == 'M':
                    day = _date(evidence['anchor_date'])
                    code = evidence['anchor_raw']
                    if (action != 'missing_ex' or not _date(evidence['list_dt']) <= day <= previous < first
                            or type(code) is not int or not 0 < code < 1000000
                            or _date(evidence['ex_date']) != first or _date(evidence['record_date']) != previous):
                        raise ValueError('Invalid missing-factor anchor')
                    _positive(evidence['anchor_factor'])
                    anchor = (day, code, _digest(evidence['anchor_digest']))
                else:
                    followup = evidence['followup']
                    steps = evidence['steps']
                    if (action not in ('restructuring', 'rights', 'halt_dividend')
                            or not published <= _date(followup['day']) <= first
                            or not followup['title'] or not followup['url']
                            or not steps or steps[-1] != recovery or steps != sorted(set(steps))
                            or any(not first < _date(d) <= recovery for d in steps)):
                        raise ValueError('Invalid delayed adjustment evidence')
                    if action == 'halt_dividend':
                        if not previous < _date(evidence['ex_date']) < first or published >= evidence['ex_date']:
                            raise ValueError('Invalid dividend during quote gap')
                    elif _positive(evidence['shares_after']) <= _positive(evidence['shares_before']):
                        raise ValueError('Missing share increase')
            elif kind == 'B1':
                if (not evidence['events'] or any(_date(event[0]) >= first for event in evidence['events'])
                        or _positive(evidence['prior_close']) == _positive(evidence['preclose'])):
                    raise ValueError('Missing contemporaneous dividend evidence')
            elif kind == 'A4':
                # Re-fetched daily observations are exact. Only the independent
                # exit control was published to three decimals in the old table.
                observed = _positive(evidence['vendor_factor'])
                rounded = Decimal(str(observed)).quantize(Decimal('0.001'), rounding=ROUND_HALF_UP)
                for field in ('vendor_sha256', 'dividend_sha256', 'quote_sha256'):
                    _digest(evidence[field])
                payload = json.dumps(case['rows'], sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
                days = [_date(r['trade_date']) for r in case['rows']]
                if (state == 'pending' or not evidence['vendor_file'] or evidence['events'] != []
                        or observed != _positive(evidence['prior_factor'])
                        or float(rounded) != recovery_factor
                        or _positive(evidence['prior_close']) != _positive(evidence['preclose'])
                        or _positive(evidence['last_close']) != _positive(evidence['recovery_preclose'])
                        or len(days) != evidence['rows_count'] or days != sorted(set(days))
                        or len({r['original'] for r in case['rows']}) != 1
                        or sha256(payload).hexdigest() != _digest(evidence['rows_sha256'])):
                    raise ValueError('Unverified vendor round trip')
            elif kind == 'equity_history':
                _validate_equity_history(case, recovery, recovery_factor)
            elif kind in ('A1', 'A2', 'A3'):
                if (observed != _positive(evidence['prior_factor'])
                        or _positive(evidence['prior_close']) != _positive(evidence['preclose'])):
                    raise ValueError('Unverified adjfactor round trip')
            else:
                raise ValueError('Unknown adjfactor evidence type')
            for row in case['rows']:
                date = _date(row['trade_date'])
                if ((kind != 'equity_history' and row['value'] != observed)
                        or row['original'] == row['value']):
                    raise ValueError('Adjfactor candidate differs from its evidence or has no effect')
                history = versions[case['secid'], date]
                if date >= recovery or revision in history:
                    raise ValueError(f"Duplicate or out-of-bounds adjfactor {case['case']}/{date}")
                history[revision] = available
                if (row['original'] is None) != (kind == 'M'):
                    raise ValueError('Only reviewed missing quotes accept a null original')
                original = None if kind == 'M' else _positive(row['original'])
                self._by_date[date].append(Observation(
                    case['case'], case['secid'], case['raw_secid'], date, original,
                    _positive(row['value']), _digest(row['digest']), recovery, evidence['recovery_raw'],
                    _digest(evidence['recovery_digest']), recovery_factor, available, revision, state, prior, anchor))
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

    def read(self, date: int, *, asof: int, preview: bool = False,
             reader: Callable[[int], pd.DataFrame] | None = None) -> ReviewResult:
        """Only exact reviewed rows can differ. Return conflicts separately for quarantine."""
        selected = self.select(date, asof=asof, preview=preview)
        source = reader or read_quotes
        raw = source(date)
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
            elif pd.notna(row.adjfactor) and row.adjfactor == entry.value:
                issues[secid] = 'vendor_converged'
            elif ((None if pd.isna(row.adjfactor) else row.adjfactor) != entry.original or
                  row_digest(date, entry.raw, secid, row.adjfactor, row.preclose, row.close, row.status) != entry.digest):
                issues[secid] = 'source_changed'
            else:
                checks = [('recovery', entry.recovery, entry.recovery_raw, entry.recovery_digest)]
                if entry.prior is not None:
                    checks.append(('prior', *entry.prior))
                if entry.anchor is not None and entry.anchor != entry.prior:
                    checks.append(('anchor', *entry.anchor))
                for label, day, code, digest in checks:
                    if day not in controls:
                        control = source(day)
                        controls[day] = control.assign(mapped=DB.secid2secid(control.secid))
                    control = controls[day]
                    match = control.loc[control.mapped == secid]
                    if len(match) != 1 or int(match.iloc[0].secid) != code:
                        issues[secid] = f'{label}_identity_changed'
                        break
                    ref = match.iloc[0]
                    if ((label == 'recovery' and (pd.isna(ref.adjfactor) or ref.adjfactor != entry.recovery_factor))
                            or row_digest(day, code, secid, ref.adjfactor, ref.preclose, ref.close, ref.status) != digest):
                        issues[secid] = f'{label}_changed'
                        break
                else:
                    result.at[pos, 'adjfactor'] = entry.value
                    applied.append(secid)
        return ReviewResult(result, tuple(applied), issues)
