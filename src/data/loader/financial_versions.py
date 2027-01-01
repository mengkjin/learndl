"""Validate whole-row financial supplements and normalize vendor publication dates."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
import csv
from datetime import date
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re

import pandas as pd

from src.proj import Logger, PATH
from src.proj.db.io.vendor_versions import AVAILABLE_FROM, REPLACED_FROM, version_columns

__all__ = [
    'FinancialVersions', 'active_financial_versions', 'canonical_dates', 'source_row_digest',
    'verified_replay_mounts', 'without_financial_versions', 'exclude_vendor_versions', 'vendor_exclusions',
    'vendor_availability_floors', 'apply_vendor_availability_floors', 'REVIEW_EVENT_COLUMNS', 'review_candidates',
]

_TABLES = frozenset(('income', 'balance', 'cashflow', 'indicator'))
_DATE_COLUMNS = ('published_date', 'available_date')
_SCOPE = ('table', 'secid', 'end_date', 'vendor_date')
_METADATA = (*_SCOPE, *_DATE_COLUMNS, 'eligible_from', 'operation', 'candidates', 'selected', 'fields', 'status', 'evidence')
REVIEW_EVENT_COLUMNS = ('vendor_date', 'available_date', 'eligible_from', 'eligible_until', 'late_from')
_NON_PAYLOAD = frozenset((*_METADATA, 'eligible_until', 'exclude_general', 'late_candidate', 'late_from'))
_ACTIONS = frozenset(('select', 'combine', 'move', 'replace', 'add', 'exclude', 'withdraw'))
# Only these reviewed versions veto a competing general template on disclosure day.
# The row digests are checked separately when applying the supplement.
_DISCLOSURE_DAY_TEMPLATES = {
    ('income', 600927, 20181231, 20211109, 'select'): '2',
    ('cashflow', 600927, 20181231, 20211109, 'combine'): '2',
    ('income', 600927, 20201231, 20211109, 'select'): '2',
    ('cashflow', 600927, 20201231, 20211109, 'combine'): '2',
    ('cashflow', 600621, 20260630, 20260827, 'select'): '4',
    ('cashflow', 600927, 20260630, 20260826, 'select'): '7',
    ('income', 712, 20260630, 20260817, 'select'): '4',
    ('income', 600621, 20260630, 20260827, 'select'): '4',
    ('income', 600927, 20260630, 20260826, 'select'): '7',
    ('income', 2961, 20260630, 20260828, 'combine'): '7',
}
_DIGEST = re.compile(r'[a-f0-9]{64}')
_BASELINE: ContextVar[bool] = ContextVar('financial_version_baseline', default=False)


def review_candidates(entry: dict, asof: int) -> tuple[str, ...]:
    """Use the same dated evidence for selection, audit boundaries and local reconciliation."""
    original = tuple(str(entry['candidates']).split('|')) if entry['candidates'] else ()
    late_from = entry.get('late_from')
    if pd.notna(late_from) and asof >= int(late_from):
        return (*original, entry['late_candidate'])
    return original


def source_row_digest(row: dict) -> str:
    """Identify a vendor row independently of its storage coordinates."""
    meta = {'secid', 'end_date', 'date', 'downloaded_at', *_DATE_COLUMNS, 'date_quality'}
    values: dict[str, str | float] = {}
    for name, value in row.items():
        if name in meta or name.startswith('_') or pd.isna(value):
            continue
        if name in {'ts_code', 'ann_date', 'f_ann_date', 'comp_type', 'report_type', 'end_type', 'update_flag'}:
            values[name] = str(value).removesuffix('.0')
        elif isinstance(value, str):
            values[name] = value
        else:
            values[name] = float(value)
    return sha256(json.dumps(values, sort_keys=True, allow_nan=False).encode()).hexdigest()


def canonical_dates(rows: pd.DataFrame, source_date: str, *, periods: pd.Series | None = None) -> pd.DataFrame:
    """Translate ordinary vendor dates with the established 2006 exception."""
    available = pd.to_numeric(rows[source_date], errors='coerce').astype('Int64')
    result = rows.assign(published_date=available.copy(), available_date=available, date_quality='vendor')
    if source_date == 'f_ann_date' and 'ann_date' in rows and periods is not None:
        vendor_ann = pd.to_numeric(rows.ann_date, errors='coerce')
        proxy = (periods.between(20060101, 20061231) & vendor_ann.gt(available)).fillna(False)
        result.loc[proxy, 'published_date'] = pd.NA
        result.loc[proxy, 'date_quality'] = 'historical_restatement_proxy'
    return result


def _day(value: object) -> date:
    return date.fromisoformat(str(value))


@lru_cache(maxsize=1)
def vendor_availability_floors() -> dict[tuple[str, int], dict[tuple[int, int, str], int]]:
    """Load evidence-bound minimum availability days for individual vendor rows."""
    path = PATH.resource / 'default_data' / 'supplement' / 'financial' / 'availability_floors.csv'
    rules: dict[tuple[str, int], dict[tuple[int, int, str], int]] = {}
    with path.open(encoding='utf-8', newline='') as source:
        for row in csv.DictReader(source):
            table, digest = row['table'], row['row_sha256']
            issuer, period, vendor, available = (int(row[key]) for key in
                                                ('secid', 'end_date', 'vendor_date', 'available_date'))
            if (table not in _TABLES or issuer < 0 or not _DIGEST.fullmatch(digest)
                    or not _day(period) <= _day(vendor) < _day(available) or not row['evidence'].strip()):
                raise ValueError(f'Invalid vendor availability floor: {table}/{issuer}/{period}/{vendor}')
            scoped = rules.setdefault((table, period), {})
            key = issuer, vendor, digest
            if key in scoped:
                raise ValueError(f'Duplicate vendor availability floor: {table}/{period}/{key}')
            scoped[key] = available
    return rules


def apply_vendor_availability_floors(
    rows: pd.DataFrame, table: str, period: int,
) -> tuple[pd.DataFrame, set[tuple[int, int]]]:
    """Delay evidence-matched payloads and identify their filing timelines."""
    rules = vendor_availability_floors().get((table, period))
    if not rules or rows.empty:
        return rows, set()
    axis = 'ann_date' if table == 'indicator' else 'f_ann_date'
    vendor = pd.to_numeric(rows[axis], errors='coerce')
    scopes = {(issuer, day) for issuer, day, _ in rules}
    minimum = pd.Series(pd.NA, index=rows.index, dtype='Int64')
    matched = set()
    for issuer, day in scopes:
        candidates = rows.loc[rows.secid.eq(issuer) & vendor.eq(day)]
        for index, row in candidates.iterrows():
            floor = rules.get((issuer, day, source_row_digest(row.to_dict())))
            if floor is not None:
                minimum.at[index] = floor
                matched.add((issuer, day))
    if not matched:
        return rows, matched
    dated = version_columns(rows)
    observed = dated[AVAILABLE_FROM]
    return dated.assign(**{AVAILABLE_FROM: observed.mask(minimum.gt(observed.fillna(0)).fillna(False), minimum)}), matched


@lru_cache(maxsize=1)
def vendor_exclusions() -> dict[tuple[str, int], dict[tuple[int, int], set[str]]]:
    """Load confirmed whole-row exclusions shared by legacy and reviewed PIT."""
    path = PATH.resource / 'default_data' / 'supplement' / 'financial' / 'exclusions.csv'
    result: dict[tuple[str, int], dict[tuple[int, int], set[str]]] = {}
    for table, issuer, period, day, digest, evidence in pd.read_csv(path, keep_default_na=False).itertuples(
            index=False, name=None):
        if (table not in _TABLES or issuer < 0 or _day(day) < _day(period)
                or not _DIGEST.fullmatch(digest) or not evidence.strip()):
            raise ValueError(f'Invalid financial exclusion: {table}/{issuer}/{period}/{day}')
        digests = result.setdefault((table, period), {}).setdefault((issuer, day), set())
        if digest in digests:
            raise ValueError(f'Duplicate financial exclusion: {table}/{issuer}/{period}/{day}/{digest}')
        digests.add(digest)
    return result


def exclude_vendor_versions(rows: pd.DataFrame, table: str, period: int) -> pd.DataFrame:
    """Remove confirmed bad payloads and preserve the history they displaced."""
    rules = vendor_exclusions().get((table, period))
    if not rules or rows.empty:
        return rows
    axis = 'ann_date' if table == 'indicator' else 'f_ann_date'
    source_days = pd.to_numeric(rows[axis], errors='coerce')
    removed = []
    expiry = {}
    quarantined = []
    for (issuer, day), digests in rules.items():
        peers = rows.loc[rows.secid.eq(issuer) & source_days.eq(day)]
        if peers.empty:
            continue
        signed = peers.apply(lambda row: source_row_digest(row.to_dict()), axis=1)
        bad = peers.loc[signed.isin(digests)]
        removed.extend(bad.index)
        if bad.empty:
            continue
        available = pd.to_numeric(bad[AVAILABLE_FROM], errors='coerce') if AVAILABLE_FROM in bad else pd.Series([day])
        quarantined.append((int(issuer), int(period), int(day), int(available.fillna(day).clip(lower=day).min())))
        if AVAILABLE_FROM not in peers:
            continue
        good = peers.loc[~peers.index.isin(bad.index)]
        axes = [field for field in ('report_type', 'comp_type', 'end_type') if field in peers]
        for _, row in bad.iterrows():
            starts = row[AVAILABLE_FROM]
            if pd.isna(starts):
                continue
            same = good.loc[good[axes].astype('string').fillna('').eq(
                row[axes].astype('string').fillna('')).all(axis=1)]
            if same[AVAILABLE_FROM].eq(starts).any():
                continue
            next_day = same.loc[same[AVAILABLE_FROM].gt(starts), AVAILABLE_FROM].min()
            expiry.update(dict.fromkeys(same.index[same[REPLACED_FROM].eq(starts).fillna(False)], next_day))
    if not removed:
        return rows
    result = rows.drop(index=removed)
    if expiry:
        result.loc[list(expiry), REPLACED_FROM] = pd.Series(expiry)
    result.attrs['confirmed_exclusions'] = tuple(quarantined)
    return result


class FinancialVersions:
    """Read dated, complete-row selections and the vendor evidence they depend on."""

    def __init__(self, path: Path):
        payload = path.read_bytes()
        self.digest = sha256(payload).hexdigest()
        self.records = pd.read_feather(path)
        if self.digest != sha256(path.read_bytes()).hexdigest():
            raise ValueError(f'Financial version supplement changed while reading: {path}')
        if not {*_METADATA, 'update_flag'}.issubset(self.records):
            raise ValueError(f'Invalid financial version columns: {path}')
        if self.records.duplicated(['table', 'secid', 'end_date', 'available_date']).any():
            raise ValueError(f'Duplicate financial version correction: {path}')
        for field, label in (('eligible_until', 'expiry'), ('late_from', 'late evidence')):
            if field not in self.records:
                continue
            try:
                self.records[field] = self.records[field].astype('Int64')
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f'Invalid financial version {label} dates: {path}') from exc
        self._periods: dict[tuple[str, int], pd.DataFrame] = {}
        for (table, period), group in self.records.groupby(['table', 'end_date'], dropna=False):
            if table not in _TABLES:
                raise ValueError(f'Invalid financial version table: {table}')
            for entry in group.to_dict('records'):
                operation = entry['operation']
                fields = str(entry['fields']).split('|') if entry['fields'] else []
                expected = str(entry['candidates']).split('|') if entry['candidates'] else []
                until = entry.get('eligible_until')
                late, observed = entry.get('late_candidate'), entry.get('late_from')
                if pd.notna(late) or pd.notna(observed):
                    if (table != 'indicator' or entry['status'] != 'confirmed' or operation not in ('select', 'combine')
                            or not _DIGEST.fullmatch(str(late)) or late in expected or pd.isna(observed)
                            or _day(observed) <= _day(entry['eligible_from'])
                            or (pd.notna(until) and _day(observed) >= _day(until))):
                        raise ValueError(f'Invalid late indicator evidence: {table}/{period}/{entry["secid"]}')
                exclusion = entry.get('exclude_general')
                if pd.notna(exclusion):
                    template = str(entry.get('comp_type'))
                    key = (table, int(str(entry['secid'])), int(str(period)), int(str(entry['vendor_date'])), operation)
                    special = _DISCLOSURE_DAY_TEMPLATES.get(key) == template
                    financial = (table in ('income', 'cashflow') and entry['status'] == 'confirmed'
                                 and operation in ('select', 'combine') and 'comp_type' in fields
                                 and (template == '2' or special) and str(entry.get('report_type')) == '1')
                    if not isinstance(exclusion, bool) or (exclusion and not financial):
                        raise ValueError(f'Invalid general-company exclusion: {table}/{period}/{entry["secid"]}')
                if (operation not in _ACTIONS or int(str(entry['secid'])) < 0
                        or not isinstance(entry['evidence'], str) or not entry['evidence'].strip()
                        or entry['status'] not in {'confirmed', 'provisional'}
                        or (entry['status'] == 'provisional' and operation not in ('select', 'combine', 'move'))
                        or _day(entry['available_date']) < _day(entry['published_date'])
                        or _day(entry['eligible_from']) < _day(entry['available_date'])
                        or (pd.notna(until) and (operation not in ('select', 'combine', 'replace')
                                               or _day(until) <= _day(entry['eligible_from'])))
                        or _day(entry['published_date']) < _day(period)
                        or int(str(entry['update_flag'])) != 99
                        or (not expected and operation != 'add')
                        or len(expected) != len(set(expected))
                        or any(not _DIGEST.fullmatch(value) for value in expected)
                        or (operation in {'select', 'combine', 'add', 'replace', 'move'}
                            and (not fields or any(field not in entry or pd.isna(entry[field]) for field in fields)))
                        or (operation in ('select', 'combine')
                            and _day(entry['available_date']) < _day(entry['vendor_date']))
                        or (operation in ('select', 'move') and entry['selected'] not in expected)):
                    raise ValueError(f'Invalid financial version correction: {table}/{period}/{entry["secid"]}')
                _day(entry['vendor_date'])
            self._periods[str(table), int(str(period))] = group

    def for_issuers(self, period: int, issuers: frozenset[int]) -> FinancialVersions:
        """Limit an already validated daily view, including related tables, without altering its source."""
        view = copy(self)
        view._periods = {key: rows.loc[rows.secid.isin(issuers)]
                         for key, rows in self._periods.items() if key[1] == period}
        view.records = self.records.loc[self.records.end_date.eq(period) & self.records.secid.isin(issuers)]
        return view

    def period(self, table: str, period: int) -> pd.DataFrame:
        """Return the reviewed exceptions for a report period."""
        return self._periods.get((table, period), pd.DataFrame())

    def events(self, table: str, quarters: tuple[int, ...]) -> set[int]:
        rows = self.records.loc[self.records.table.eq(table) & self.records.end_date.isin(quarters)]
        return {int(day) for field in REVIEW_EVENT_COLUMNS if field in rows for day in rows[field].dropna()}

    @staticmethod
    def _validate_payload(entry: dict, payload: dict[str, object], candidates: pd.DataFrame) -> None:
        operation = entry['operation']
        if operation not in ('select', 'combine', 'move'):
            return
        indexed = {str(row['_vendor_digest']): row for row in candidates.to_dict('records')}
        if operation != 'combine':
            source = indexed.get(str(entry['selected']))
            if source is not None and source_row_digest(dict(payload, update_flag=source['update_flag'])) == entry['selected']:
                return
        else:
            evidence = json.loads(str(entry['selected']))
            if (isinstance(evidence, dict) and set(evidence) == set(str(entry['fields']).split('|'))
                    and set(evidence.values()) <= indexed.keys()):
                peers = [indexed[digest] for digest in set(evidence.values())]
                fields = {field: mapped for field, mapped in payload.items() if field != 'update_flag'}
                if all(all(pd.notna(row.get(field)) and source_row_digest({field: row[field]})
                           == source_row_digest({field: value})
                           for row in ([indexed[evidence[field]]] if field in evidence else peers))
                       for field, value in fields.items()):
                    return
        raise ValueError(f'Financial supplement payload differs from its evidence: '
                         f'{entry["table"]}/{entry["secid"]}/{entry["end_date"]}/{entry["vendor_date"]}')

    def apply(self, rows: pd.DataFrame, table: str, period: int, asof: int, *, prepared: pd.DataFrame,
              only_issuer: int | None = None) -> pd.DataFrame:
        """Apply one guarded record per scope, including exclusions before a moved date."""
        entries = self.period(table, period)
        if entries.empty:
            return rows
        if only_issuer is not None:
            entries = entries.loc[entries.secid.eq(only_issuer)]
        due = entries.vendor_date.le(asof)
        if 'late_from' in entries:
            due |= entries.late_from.notna()
        if not due.any():
            return rows
        original_rows = entries.loc[entries.status.eq('confirmed') & entries.operation.isin(('select', 'move'))
                                    & entries.available_date.eq(entries.vendor_date) & entries.eligible_from.le(asof)]
        originals = {(entry['secid'], entry['vendor_date']): entry['selected'] for entry in original_rows.to_dict('records')}
        removed = set()
        disclosure_veto = set()
        quarantine_rows = []
        additions = []
        applied = set()
        premature = set()
        for entry in entries.loc[due].to_dict('records'):
            issuer = entry['secid']
            vendor_day, available = int(entry['vendor_date']), int(entry['available_date'])
            starts = int(entry['eligible_from'])
            operation = entry['operation']
            until = entry.get('eligible_until')
            expired = pd.notna(until) and asof >= int(until)
            # A replaced episode remains evidence. A later copy cannot reset the first known day.
            observed = entry.get('late_from')
            late_matches = True
            if pd.notna(observed):
                digest = entry['late_candidate']
                seen = prepared.loc[prepared.available_date.le(asof) & prepared['_version_issuer'].eq(issuer)
                                    & prepared['_vendor_digest'].eq(digest)]
                early = seen.loc[seen.available_date.lt(observed)]
                if not early.empty:
                    premature.update(early.index)
                    removed.update(rows.index[rows['_version_issuer'].eq(issuer) & rows['_vendor_digest'].eq(digest)])
                    late_matches = False
                elif asof >= observed:
                    late_matches = (not seen.empty and seen.available_date.min() == observed
                                    and seen['_vendor_day'].lt(vendor_day).all())
                if asof < vendor_day:
                    continue
            # Expired selections are still evidence of the original line for moves.
            if expired and operation in ('select', 'combine'):
                continue
            matching = rows.loc[rows['_version_issuer'].eq(issuer) & rows['_vendor_digest'].notna()]
            history = matching.loc[matching['_vendor_day'].le(vendor_day)]
            expected = set(review_candidates(entry, asof))
            known = set(history['_vendor_digest'])
            vendor_rows = history.loc[history['_vendor_day'].eq(vendor_day)]
            if operation in {'replace', 'exclude'} or (operation == 'move' and available > vendor_day):
                # Quarantine known bad dates across acquisitions, independently of the approval guard.
                misdated = matching.loc[matching['_vendor_day'].eq(vendor_day) & matching['_vendor_digest'].isin(expected)]
                if operation == 'move':
                    selected = misdated.loc[misdated['_vendor_digest'].eq(entry['selected'])]
                    if entry['status'] == 'confirmed' or selected.empty or not known <= expected:
                        misdated = selected
                    elif (original := originals.get((issuer, vendor_day))) and original != entry['selected']:
                        misdated = misdated.loc[misdated['_vendor_digest'].ne(original)]
                if not misdated.empty:
                    removed.update(misdated.index)
                    quarantine_rows.append((issuer, period, vendor_day, int(misdated.available_date.min())))
            guard = late_matches and known == expected
            if not guard:
                if asof >= starts and only_issuer is None:
                    Logger.only_once(f'Financial supplement evidence changed {table} secid={issuer} '
                                     f'end={period} ann={vendor_day}', mark=f'financial/{table}/{issuer}/{period}/{vendor_day}')
                continue
            if operation in {'add', 'replace', 'move', 'withdraw'} and matching['_vendor_day'].between(
                    vendor_day, available, inclusive='right').any():
                continue
            # Block only the matching competing template on disclosure day.
            # Never expose the reviewed payload before its eligibility date.
            if (asof == vendor_day == entry['published_date'] and asof < starts
                    and entry.get('exclude_general') is True
                    and _DISCLOSURE_DAY_TEMPLATES.get((table, issuer, period, vendor_day, operation))
                    == str(entry.get('comp_type'))):
                self._validate_payload(entry, {str(k): v for k, v in entry.items()
                                               if k not in _NON_PAYLOAD and pd.notna(v)}, vendor_rows)
                disclosure_veto.update(vendor_rows.index)
            if asof < starts or expired:
                continue
            applied.add((issuer, period, vendor_day, available))
            if operation != 'exclude':
                values = {str(k): v for k, v in entry.items() if k not in _NON_PAYLOAD and pd.notna(v)}
                self._validate_payload(entry, values, vendor_rows)
                if entry.get('exclude_general') is True:
                    values['_exclude_general'] = True
                version_day = vendor_day if operation in ('select', 'combine') else entry['published_date']
                additions.append(dict(values, secid=issuer, end_date=period, update_flag=99,
                                      published_date=entry['published_date'], available_date=available,
                                      date_quality=entry['status'], _vendor_day=version_day,
                                      _version_issuer=issuer, _whole_withdrawn=operation == 'withdraw',
                                      _review_vendor_date=vendor_day, _review_available=available,
                                      _review_from=entry['eligible_from']))
        result = rows.drop(index=list(removed))
        if disclosure_veto:
            result['_exclude_general'] = result.index.isin(disclosure_veto)
        if additions:
            extra = pd.DataFrame(additions)
            if result.empty:
                result = extra.reindex(columns=result.columns.union(extra.columns, sort=False))
            else:
                result = pd.concat([result, extra], ignore_index=True)
        result.attrs['applied_versions'] = frozenset(applied)
        result.attrs['quarantined_versions'] = tuple(quarantine_rows)
        result.attrs['premature_versions'] = tuple(sorted(premature))
        return result


@lru_cache(maxsize=2)
def _load_versions(path: Path) -> FinancialVersions:
    return FinancialVersions(path)


@lru_cache(maxsize=1)
def verified_replay_mounts() -> bool:
    mountinfo = Path('/proc/self/mountinfo')
    if not mountinfo.is_file():
        return False
    overlays = {line.split()[4].replace('\\040', ' ') for line in mountinfo.read_text().splitlines()
                if ' - overlay ' in line}
    return {str(PATH.data), str(PATH.interim), str(PATH.result)} <= overlays


@contextmanager
def without_financial_versions():
    from .financial_data import _observation_cache

    token = _BASELINE.set(True)
    cache = _observation_cache.set(None)
    try:
        yield
    finally:
        _observation_cache.reset(cache)
        _BASELINE.reset(token)


def active_financial_versions() -> FinancialVersions | None:
    """Enable reviewed inputs inside the dedicated and verified replay mount."""
    if _BASELINE.get() or os.environ.get('LEARNDL_FINANCIAL_VERSION_POLICY') != 'reviewed':
        return None
    root = Path('/run/learndl-financial-replay')
    if (os.environ.get('LEARNDL_FINANCIAL_REPLAY_GENERATION') != str(root)
            or not (root / 'comparison.json').is_file() or not verified_replay_mounts()):
        raise RuntimeError('Reviewed financial versions require the isolated replay launcher')
    return _load_versions(PATH.resource / 'default_data' / 'supplement' / 'financial' / 'versions.feather')
