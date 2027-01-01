"""Read financial history as complete rows at a point-in-time cutoff."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from csv import DictReader
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import TYPE_CHECKING

import pandas as pd

from src.proj import CALENDAR, DB, Logger, PATH
from src.proj.db.io.vendor_versions import AVAILABLE_FROM, REPLACED_FROM, VERSION_COLUMNS

from .financial_versions import (
    REVIEW_EVENT_COLUMNS, FinancialVersions, apply_vendor_availability_floors, canonical_dates, exclude_vendor_versions,
    source_row_digest,
)
from .free_cash_flow import FREE_CASH_FLOW_START

if TYPE_CHECKING:
    from .financial_supplements import FinancialSupplements

__all__ = ['FinancialPIT', 'financial_pit_cache', 'statement_history', 'statement_fields', 'statement_peers',
           'StatementProtection']

_KEYS = ['secid', 'end_date']
_DATES = ['published_date', 'available_date']
_IDENTITY = {*_KEYS, *_DATES, *VERSION_COLUMNS, 'ann_date', 'f_ann_date', 'ts_code', 'date', 'date_quality',
             'update_flag', 'report_type', 'end_type'}
_CORE = frozenset(('income', 'balance', 'cashflow', 'indicator'))
# Independently evidenced statements released alongside preliminary earnings.
# Only RecoveredFilings can supply these rows after verifying every amount.
# Keys include both knowledge boundaries so a different version is not exempt.
_COMPARISONS = frozenset({
    ('income', 600908, 20171231, 20180110, 20180111, 20180330),
    ('income', 600908, 20181231, 20190125, 20190126, 20190330),
    ('income', 601009, 20171231, 20180123, 20180124, 20180426),
    ('income', 601128, 20171231, 20180104, 20180105, 20180331),
    ('balance', 601231, 20260630, 20260729, 20260730, 20260827),
    ('income', 601231, 20260630, 20260729, 20260730, 20260827),
    ('income', 603323, 20171231, 20180116, 20180117, 20180426),
    ('income', 603323, 20181231, 20190117, 20190118, 20190426),
})
_CASH_DERIVATIVES = {'cashflow': frozenset({'free_cashflow'}),
                     'indicator': frozenset({'fcff', 'fcfe', 'fcff_ps', 'fcfe_ps'})}
_STORE: ContextVar[Callable[..., pd.DataFrame] | None] = ContextVar('financial_pit_partitions', default=None)
_PREPARED: ContextVar[Callable[..., pd.DataFrame] | None] = ContextVar('financial_pit_prepared', default=None)
_HISTORY: ContextVar[Callable[..., pd.DataFrame] | None] = ContextVar('financial_pit_history', default=None)
_SELECTED: ContextVar[Callable[..., tuple[pd.DataFrame, pd.DataFrame]] | None] = ContextVar(
    'financial_pit_selected', default=None)


def _read(table: str, period: int) -> pd.DataFrame:
    return DB.load('financial', table, period, vendor_history=True, check_na_cols=False)


def _read_daily(issuers: frozenset[int], table: str, period: int) -> pd.DataFrame:
    """Filter complete issuer histories before converting to pandas, preserving Feather dtypes."""
    import polars as pl
    import pyarrow as pa

    path = DB.DBPath('financial', table).path_exact(period)
    if path.suffix == '.feather' and path.is_file():
        try:
            rows = DB.load_pl('financial', table, period, vendor_history=True, check_na_cols=False, missing_ok=False)
            if 'secid' in rows.columns and rows.schema['secid'].is_integer():
                subset = rows.filter(pl.col('secid').is_in(sorted(issuers)))
                # Pandas extension columns (especially nullable date boundaries) must survive the round trip.
                with path.open('rb') as source:
                    schema = pa.ipc.open_file(source).schema
                return subset.to_arrow().cast(schema).to_pandas().reset_index(drop=True)
        except (OSError, ValueError, TypeError, pa.ArrowException, pl.exceptions.PolarsError) as exc:
            Logger.warning(f'Daily PIT {table}/{period} using standard reader: {type(exc).__name__}')
    frame = _read(table, period)
    return frame if frame.empty else frame.loc[frame.secid.isin(issuers)].reset_index(drop=True)


@contextmanager
def financial_pit_cache(*, issuers: frozenset[int] | None = None):
    """Keep bounded raw partition caches within one input generation."""
    if issuers is None and _STORE.get() is not None:
        yield
        return
    reader = _read if issuers is None else partial(_read_daily, issuers)
    token = _STORE.set(lru_cache(maxsize=24)(reader))
    prepared_token = _PREPARED.set(lru_cache(maxsize=24)(statement_history))
    history_token = _HISTORY.set(lru_cache(maxsize=24)(_reviewed_history))
    selection_token = _SELECTED.set(lru_cache(maxsize=24)(FinancialPIT._statement))
    try:
        yield
    finally:
        _SELECTED.reset(selection_token)
        _HISTORY.reset(history_token)
        _PREPARED.reset(prepared_token)
        _STORE.reset(token)


def _raw(table: str, period: int) -> pd.DataFrame:
    return (_STORE.get() or _read)(table, period)


def statement_fields(rows: pd.DataFrame) -> list[str]:
    """Return business columns, including company type used by statement consumers."""
    return [str(name) for name in rows if name not in _IDENTITY and not str(name).startswith('_')]


def _valid_days(values: pd.Series) -> pd.Series:
    strings = values.astype('string').str.removesuffix('.0')
    strings = strings.where(strings.str.fullmatch(r'[0-9]{8}').fillna(False))
    days = pd.to_datetime(strings, format='%Y%m%d', errors='coerce')
    return pd.to_numeric(strings.where(days.notna()), errors='coerce').astype('Int64')


def _with_knowledge(rows: pd.DataFrame) -> pd.DataFrame:
    dates = rows.available_date
    if AVAILABLE_FROM in rows:
        later = rows[AVAILABLE_FROM]
        dates = dates.mask(later.gt(dates).fillna(False), later)
    return rows.assign(available_date=dates)


def _live(rows: pd.DataFrame, asof: int | pd.Series) -> pd.DataFrame:
    visible = rows.available_date.le(asof)
    for col in (REPLACED_FROM, '_until'):
        if col in rows:
            visible &= ~rows[col].between(1, asof).fillna(False)
    return rows.loc[visible].copy()


def _announcements(table: str, period: int, asof: int | pd.Series, *, include_superseded: bool = False) -> pd.DataFrame:
    rows = _raw(table, period)
    if rows.empty:
        return rows
    if table == 'mainbz':
        # A segment is usable only after the corresponding published filing.
        filings = _announcements('disclosure', period, asof)
        if filings.empty:
            return rows.iloc[:0]
        actual = filings.sort_values('available_date').drop_duplicates('secid').set_index('secid')
        days = rows.secid.map(actual.published_date).astype('Int64')
        available = rows.secid.map(actual.available_date).astype('Int64')
    else:
        axis = 'actual_date' if table == 'disclosure' else 'ann_date'
        days = _valid_days(rows[axis])
        available = days
    dated = _with_knowledge(rows.assign(published_date=days, available_date=available))
    # The audit batches one cutoff per source issuer. The ordinary reader uses one scalar.
    cutoff = dated.secid.map(asof) if isinstance(asof, pd.Series) else asof
    visible = dated.loc[dated.available_date.le(cutoff)] if include_superseded else _live(dated, cutoff)
    return visible.drop(columns=list(VERSION_COLUMNS), errors='ignore').reset_index(drop=True)


def _without_preliminary(rows: pd.DataFrame, period: int, asof: int | pd.Series) -> pd.DataFrame:
    """Exclude a known preliminary release from the formal statement timeline."""
    if rows.empty:
        return rows
    formal = _announcements('disclosure', period, asof, include_superseded=True)
    actual = formal.groupby('secid').published_date.min() if not formal.empty else pd.Series(dtype='Int64')
    dates = rows.secid.map(actual)
    early = rows['_vendor_day'].lt(dates).fillna(False) | dates.isna()
    if not early.any():
        return rows
    for table in ('forecast', 'express'):
        published = _announcements(table, period, asof, include_superseded=True)
        if published.empty:
            continue
        preliminary = pd.MultiIndex.from_arrays([published.secid, published.published_date])
        dates = pd.MultiIndex.from_arrays([rows.secid, rows['_vendor_day']])
        remove = early.reindex(rows.index) & dates.isin(preliminary)
        if table == 'express':
            remove &= ~rows.date_quality.eq('recovered_comparison')
        rows = rows.loc[~remove]
    return rows


def _event_days(rows: pd.DataFrame, columns: tuple[str, ...]) -> set[int]:
    return {int(day) for column in columns if column in rows for day in rows[column].dropna() if day}


def _filing_event_days(period: int, *, issuers: set[int] | None = None) -> set[int]:
    days: set[int] = set()
    for table, axis in (('disclosure', 'actual_date'), ('forecast', 'ann_date'), ('express', 'ann_date')):
        raw = _raw(table, period)
        if raw.empty:
            continue
        if issuers is not None:
            raw = raw.loc[raw.secid.isin(issuers)]
        days.update(map(int, _valid_days(raw[axis]).dropna()))
        days.update(_event_days(raw, (AVAILABLE_FROM, REPLACED_FROM)))
    return days


def statement_history(table: str, period: int, versions: FinancialVersions,
                      supplements: FinancialSupplements | None) -> pd.DataFrame:
    """Prepare source rows, publication dates, and compatible recovered filings."""
    raw = exclude_vendor_versions(_raw(table, period), table, period)
    exclusions = raw.attrs.get('confirmed_exclusions', ())
    raw, _ = apply_vendor_availability_floors(raw, table, period)
    axis = 'ann_date' if table == 'indicator' else 'f_ann_date'
    if supplements is not None:
        raw = supplements.append(table, period, raw)
    if raw.empty:
        rows = pd.DataFrame(columns=[*_KEYS, *_DATES, '_vendor_day', '_version_issuer', '_vendor_digest'])
    else:
        raw = raw.assign(end_date=period)
        if table != 'indicator':
            raw = raw.loc[raw.report_type.astype('string').isin(['1', '5'])]
        raw = raw.loc[raw.secid.ge(0)]
        days = _valid_days(raw[axis])
        rows = canonical_dates(raw.assign(**{axis: days}), axis, periods=raw.end_date)
        days = days.where(days.ge(period))
        rows = rows.loc[days.notna()].assign(_vendor_day=days.dropna())
        rows = _with_knowledge(rows)
        if supplements is not None:
            issuers = supplements.alias(rows[_KEYS], 99991231).secid
        else:
            issuers = rows.secid
        targeted = versions.period(table, period)
        match = (issuers.isin(targeted.secid) if not targeted.empty else pd.Series(False, index=rows.index))
        match &= pd.to_numeric(rows.update_flag, errors='coerce').ne(99)
        rows = rows.assign(_version_issuer=issuers, _vendor_digest=pd.Series(pd.NA, index=rows.index, dtype='string'))
        rows.loc[match, '_vendor_digest'] = [source_row_digest(record) for record in raw.loc[rows.index[match]].to_dict('records')]
    if exclusions:
        rows.attrs['confirmed_exclusions'] = exclusions
    if supplements is None or supplements.recovered is None:
        return rows.reset_index(drop=True)
    recovered = supplements.recovered.filings(table, (period,))
    if recovered.empty:
        return rows.reset_index(drop=True)
    extra = recovered.assign(available_date=recovered.ann_date, published_date=recovered.published,
                             _vendor_day=recovered.published, update_flag=-2, date_quality='recovered')
    scope = recovered[['secid', 'published', 'ann_date', '_until']].itertuples(index=False, name=None)
    comparison = [(table, code, period, published, start, stop) in _COMPARISONS
                  for code, published, start, stop in scope]
    extra.loc[comparison, 'date_quality'] = 'recovered_comparison'
    if not rows.empty:
        first = supplements.alias(rows[[*_KEYS, 'available_date']], 99991231).groupby('secid').available_date.min()
        code = supplements.alias(extra[_KEYS], 99991231).secid
        extra = extra.loc[extra.available_date.lt(code.map(first).fillna(99991231))]
    if not extra.empty:
        events = rows.attrs.get('confirmed_exclusions', ())
        rows = pd.concat([rows, extra], ignore_index=True)
        rows.attrs['confirmed_exclusions'] = events
    return rows.reset_index(drop=True)


def _history_identity(row: dict) -> int | tuple[int, int, int]:
    origin = row.get('_history_row')
    if pd.notna(origin):
        return int(origin)
    return int(row['_version_issuer']), int(row['_review_vendor_date']), int(row['_review_available'])


def _reviewed_history(table: str, period: int, versions: FinancialVersions,
                      supplements: FinancialSupplements | None) -> pd.DataFrame:
    """Collect first observable appearances by replaying reviewed issuers at input changes."""
    prepared = (_PREPARED.get() or statement_history)(table, period, versions, supplements)
    entries = versions.period(table, period)
    history: list[dict] = []
    availability: dict[int | tuple[int, int, int], int] = {}
    if entries.empty:
        return prepared.iloc[:0]
    for issuer, group in entries.groupby('secid'):
        code = int(str(issuer))
        source = prepared.loc[prepared['_version_issuer'].eq(code) & prepared['_vendor_digest'].notna()].copy()
        source['_history_row'] = source.index
        dates = _event_days(source, ('available_date', REPLACED_FROM, '_until'))
        dates.update(_event_days(group, REVIEW_EVENT_COLUMNS))
        dates.update(_filing_event_days(period, issuers={code, *map(int, source.secid)}))
        for day in sorted(dates):
            observed = _without_preliminary(_live(source, day), period, day)
            reviewed = versions.apply(observed, table, period, day, prepared=source, only_issuer=code)
            for row in reviewed.to_dict('records'):
                identity = _history_identity(row)
                if identity in availability:
                    continue
                availability[identity] = max(day, int(row['available_date']))
                row['available_date'] = availability[identity]
                row.pop('_history_row', None)
                history.append(row)
    result = pd.DataFrame(history) if history else prepared.iloc[:0]
    result.attrs['reviewed_availability'] = availability
    return result


def _general_exclusion_days(rows: pd.DataFrame) -> pd.Series:
    if '_exclude_general' not in rows:
        return pd.Series(dtype='Int64')
    reviews = rows.loc[rows['_exclude_general'].eq(True)]
    return reviews.groupby('secid')['_vendor_day'].max()


def statement_peers(rows: pd.DataFrame, table: str, general_only: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return eligible history and all distinct top business rows for both reads and interval checks."""
    if general_only:
        eligible = _ordinary_consolidated(rows)
        exclusions = _general_exclusion_days(rows)
        if not exclusions.empty:
            # Only a live, evidence-matched review can veto the competing template.
            # An older general report cannot substitute for the reviewed financial report.
            boundary = rows.secid.map(exclusions)
            eligible &= boundary.isna() | rows['_vendor_day'].gt(boundary)
        quality = rows.get('date_quality', pd.Series('', index=rows.index))
        rows = rows.loc[eligible | quality.eq('quarantined')]
    visible_history = rows
    if rows.empty:
        return rows, rows
    flags = pd.to_numeric(rows['update_flag'], errors='coerce').fillna(-1)
    if table != 'indicator' and 'report_type' in rows:
        types = rows.report_type.astype('string')
        have_current = types.eq('1').groupby(rows.secid).transform('any')
        rows = rows.loc[flags.eq(99) | ~types.eq('5').fillna(False) | ~have_current]
        flags = flags.loc[rows.index]
    rows = rows.assign(_flag=flags)
    # Knowledge gates determine eligibility. A late copy of an older report
    # must not undo an already published newer report.
    for name in ('_vendor_day', '_flag'):
        rows = rows.loc[rows[name].eq(rows.groupby('secid', sort=False)[name].transform('max'))]
    fields = statement_fields(rows)
    business = [*_KEYS, *fields]
    peers = rows.drop_duplicates(business)
    return visible_history, peers


@dataclass(frozen=True)
class StatementProtection:
    """Retain the exact input peers and the reason for an intentional missing value."""

    secid: int
    kind: str
    fields: tuple[str, ...]
    rows: pd.DataFrame


def _ordinary_consolidated(frame: pd.DataFrame) -> pd.Series:
    types = frame.reindex(columns=['comp_type', 'report_type'])
    return (pd.to_numeric(types.comp_type, errors='coerce').eq(1)
            & pd.to_numeric(types.report_type, errors='coerce').eq(1)).fillna(False)


@dataclass(frozen=True)
class _CashTemplate:
    asof: int
    ticker: int
    active: int
    indicator_rows: frozenset[str]
    original_cash: frozenset[str]
    current_cash: frozenset[str]
    visible_cash: frozenset[str]
    public: bool = False


@lru_cache(maxsize=1)
def _reviewed_cash_templates() -> dict[tuple[int, int, int], list[_CashTemplate]]:
    """Bind the reviewed indicator pairs to visible cash-flow evidence at each transition."""
    path = PATH.resource / 'default_data' / 'supplement' / 'financial' / 'cashflow_templates.csv'
    result: dict[tuple[int, int, int], list[_CashTemplate]] = {}
    with path.open(encoding='utf-8', newline='') as stream:
        for row in DictReader(stream):
            key = int(row['issuer']), int(row['period']), int(row['vendor'])
            proof = _CashTemplate(int(row['asof']), int(row['ticker']), int(row['active']),
                                  frozenset(row['indicator_rows'].split('|')), frozenset(row['original_cash'].split('|')),
                                  frozenset(row['current_cash'].split('|')), frozenset(row['visible_cash'].split('|')))
            result.setdefault(key, []).append(proof)
    with path.with_name('public_cashflow_templates.csv').open(encoding='utf-8', newline='') as stream:
        for row in DictReader(stream):
            issuer, period, vendor = int(row['issuer']), int(row['period']), int(row['vendor'])
            day = int(row['asof'])
            visible = frozenset(filter(None, row['visible_cash'].split('|')))
            if not int(row['published']) < vendor <= day:
                raise ValueError('Invalid public cash-flow proof date')
            proof = _CashTemplate(day, issuer, day, frozenset(row['indicator_rows'].split('|')),
                                  frozenset(), visible, visible, public=True)
            result.setdefault((issuer, period, vendor), []).append(proof)
    return result


def _reviewed_template_matches(proof: _CashTemplate, key: tuple[int, int, int], indicator: pd.DataFrame,
                               cash: pd.DataFrame, latest: pd.DataFrame) -> bool:
    """Reject withdrawals, altered peers and unreviewed cash-flow transitions."""
    issuer, period, vendor = key
    if len(indicator) != 2 or (latest.empty and not proof.public):
        return False
    for rows in (indicator, cash):
        if rows.empty and proof.public:
            continue
        if rows.empty or '_version_issuer' not in rows or not rows['_version_issuer'].eq(issuer).fillna(False).all():
            return False
        if not rows.end_date.eq(period).fillna(False).all():
            return False
        if any(rows[col].eq(True).any() for col in ('_whole_withdrawn', '_whole_blocked') if col in rows):
            return False
        if 'date_quality' in rows and rows.date_quality.eq('quarantined').any():
            return False
    if not indicator.available_date.eq(vendor).fillna(False).all():
        return False
    if proof.public:
        # The filing proves the template only. It never supplies a statement or an amount.
        if not cash.empty and (not _ordinary_consolidated(cash).all()
                               or not cash.available_date.eq(proof.asof).fillna(False).all()):
            return False
        return all(len(frame) == len(expected)
                   and {source_row_digest(row) for row in frame.to_dict('records')} == expected
                   for frame, expected in ((indicator, proof.indicator_rows), (cash, proof.visible_cash)))
    original = cash.loc[cash._vendor_day.eq(vendor)]
    if original.empty or not original.available_date.eq(vendor).fillna(False).all():
        return False
    if not _ordinary_consolidated(cash.loc[cash._vendor_day.ge(vendor)]).all():
        return False
    if not latest._vendor_day.eq(proof.active).fillna(False).all():
        return False
    _, first = statement_peers(original, 'cashflow', False)
    for expected, frame in ((proof.indicator_rows, indicator), (proof.original_cash, first),
                            (proof.current_cash, latest), (proof.visible_cash, cash)):
        actual = {source_row_digest(row) for row in frame.to_dict('records')}
        if actual != expected:
            return False
    return True


def _cash_disputes(peers: pd.DataFrame, table: str) -> dict[int, tuple[str, ...]]:
    """Admit only ties whose complete non-vendor business payload agrees, including nulls."""
    allowed = _CASH_DERIVATIVES[table]
    fields = statement_fields(peers)
    stable = [f for f in fields if f not in allowed]
    candidates = peers.drop_duplicates([*_KEYS, *stable])
    unique = candidates.loc[~candidates.duplicated(_KEYS, keep=False), 'secid']
    eligible = peers.loc[peers.secid.isin(unique)]
    result = {}
    for code, group in eligible.groupby('secid', sort=False):
        if (not group._flag.isin([0, 1]).all() or group._vendor_day.nunique(dropna=False) != 1
                or group.get('_whole_withdrawn', pd.Series(dtype=bool)).eq(True).any()):
            continue
        if table == 'cashflow' and not _ordinary_consolidated(group).all():
            continue
        if table == 'indicator' and 'comp_type' in group and not pd.to_numeric(
                group.comp_type.dropna(), errors='coerce').eq(1).all():
            continue
        disputed = tuple(f for f in fields if f in allowed and group[f].nunique(dropna=False) > 1)
        if disputed:
            result[int(str(code))] = disputed
    return result


@dataclass(frozen=True)
class FinancialPIT:
    """Serve one consolidated statement per issuer and period from a frozen input view."""

    versions: FinancialVersions
    supplements: FinancialSupplements | None

    def observations(self, table: str, period: int, asof: int, *, include_superseded: bool = False) -> pd.DataFrame:
        """Return source records eligible at an as-of date, before choosing the latest."""
        prepared = (_PREPARED.get() or statement_history)(table, period, self.versions, self.supplements)
        if include_superseded:
            ordinary = prepared.loc[prepared.available_date.le(asof) & prepared['_vendor_digest'].isna()]
            live = _without_preliminary(ordinary, period, asof)
            reviewed = (_HISTORY.get() or _reviewed_history)(table, period, self.versions, self.supplements)
            visible = reviewed.loc[reviewed.available_date.le(asof)]
            if not visible.empty:
                live = pd.concat([live, visible], ignore_index=True)
        else:
            observed = _without_preliminary(_live(prepared, asof), period, asof)
            live = self.apply_reviews(prepared, observed, table, period, asof)
        if self.supplements is not None:
            live = self.supplements.alias(live, asof)
        return live

    def announcement_events(self, table: str, period: int, asof: int, *, latest: bool) -> pd.DataFrame:
        """Keep first disclosures for calendars and let formal reports take over in latest-event reads."""
        events = self.observations(table, period, asof, include_superseded=True)
        if latest and '_until' in events:
            # An expired statement no longer supplies values. Its publication remains a historical
            # event even if a machine is missing the successor, so never fall back to an older period.
            expired = events.date_quality.eq('recovered_comparison') & events['_until'].le(asof)
            if expired.any():
                # The event reader uses the next session for a weekend release. Until then
                # the new announcement has no observed quote with which to replace the old one.
                eligible = ~expired & events.available_date.le(int(CALENDAR.td(asof)))
                successors = events.loc[eligible].groupby('secid').available_date.max()
                replaced = events.secid.map(successors).ge(events['_until']).fillna(False)
                events = events.loc[~(expired & replaced)]
        return events.reindex(columns=[*_KEYS, *_DATES])

    def apply_reviews(self, prepared: pd.DataFrame, observed: pd.DataFrame, table: str, period: int, asof: int,
                      *, only_issuer: int | None = None) -> pd.DataFrame:
        """Apply the identical version policy to a full cutoff or an isolated issuer in the audit."""
        if not self.versions.period(table, period).empty:
            observed = observed.assign(_history_row=observed.index)
        approved = self.versions.apply(observed, table, period, asof, prepared=prepared, only_issuer=only_issuer)
        live = _live(approved, asof)
        reviewed = live['_vendor_digest'].notna() | live.get('_review_vendor_date', pd.Series(pd.NA, index=live.index)).notna()
        if reviewed.any():
            history = (_HISTORY.get() or _reviewed_history)(table, period, self.versions, self.supplements)
            availability = history.attrs['reviewed_availability']
            live.loc[reviewed, 'available_date'] = [availability[_history_identity(row)]
                                                    for row in live.loc[reviewed].to_dict('records')]
        live = live.drop(columns='_history_row', errors='ignore')
        represented = set(live['_version_issuer'].dropna())
        quarantined = (*approved.attrs.get('quarantined_versions', ()),
                       *prepared.attrs.get('confirmed_exclusions', ()))
        missing = [dict(secid=code, end_date=period, _version_issuer=code, _vendor_day=vendor,
                        available_date=available, update_flag=99, date_quality='quarantined',
                        _whole_withdrawn=True)
                   for code, period, vendor, available in quarantined
                   if code not in represented and available <= asof and (only_issuer is None or code == only_issuer)]
        if missing:
            live = pd.concat([live, pd.DataFrame(missing)], ignore_index=True)
            live.attrs.update(approved.attrs)
        return live

    def dates(self, table: str, period: int) -> set[int]:
        """Include local acquisition, expiration, supplement, and listing boundaries."""
        prepared = (_PREPARED.get() or statement_history)(table, period, self.versions, self.supplements)
        days = _event_days(prepared, ('available_date', REPLACED_FROM, '_until'))
        days.update(self.versions.events(table, (period,)))
        days.update(_filing_event_days(period))
        if self.supplements is not None:
            days.update(self.supplements.events(table, (period,)))
        if table == 'indicator' and period >= FREE_CASH_FLOW_START:
            days.update(self.dates('cashflow', period))
        return days

    def _general_cashflow(self, period: int, asof: int | pd.Series, ties: pd.DataFrame) -> set[int]:
        """Require same-version evidence, retaining only individually reviewed transitions."""
        if ties.empty:
            return set()
        points = ties.drop_duplicates('secid').set_index('secid')['_vendor_day']
        days = asof.reindex(points.index) if isinstance(asof, pd.Series) else pd.Series(asof, index=points.index)
        eligible: set[int] = set()
        for day, request in days.groupby(days):
            cash = self.observations('cashflow', period, int(str(day)))
            # An interval batch uses the canonical issuer even before a ticker switch.
            if not cash.empty and isinstance(asof, pd.Series) and self.supplements is not None:
                cash = self.supplements.alias(cash, 99991231)
            accepted: set[int] = set()
            latest = cash
            if not cash.empty:
                _, latest = statement_peers(cash.loc[cash.secid.isin(request.index)], 'cashflow', False)
            if not latest.empty:
                ok = _ordinary_consolidated(latest) & latest._vendor_day.eq(latest.secid.map(points)).fillna(False)
                if '_whole_withdrawn' in latest:
                    ok &= ~latest['_whole_withdrawn'].eq(True).fillna(False)
                matched = ok.groupby(latest.secid).all()
                accepted = set(map(int, matched.index[matched]))
            # Only the reviewed pairs can retain masking after cash flow advances first.
            # A scalar read uses the ticker as of that day. Interval batches use the issuer.
            for key, history in _reviewed_cash_templates().items():
                issuer, report, vendor = key
                if report != period:
                    continue
                active = [row for row in history if row.asof <= int(str(day))]
                if not active:
                    continue
                proof = max(active, key=lambda row: row.asof)
                code = issuer if isinstance(asof, pd.Series) else proof.ticker
                if code not in request.index or points.at[code] != vendor:
                    continue
                accepted.discard(code)
                if _reviewed_template_matches(proof, key, ties.loc[ties.secid.eq(code)],
                                              cash if cash.empty else cash.loc[cash.secid.eq(code)],
                                              latest if latest.empty else latest.loc[latest.secid.eq(code)]):
                    accepted.add(code)
            eligible.update(accepted)
        return eligible

    def resolve_peers(self, peers: pd.DataFrame, table: str, period: int,
                      asof: int | pd.Series) -> tuple[pd.DataFrame, list[StatementProtection]]:
        """Use one decision for actual reads and preflight, preserving evidence outside the selected row."""
        if table not in _CASH_DERIVATIVES or period < FREE_CASH_FLOW_START or peers.empty:
            return peers, []
        ties = peers.loc[peers.duplicated(_KEYS, keep=False)]
        if ties.empty:
            return peers, []
        disputes = _cash_disputes(ties, table)
        if table == 'indicator' and disputes:
            valid = self._general_cashflow(period, asof, ties.loc[ties.secid.isin(disputes)])
            disputes = {code: fields for code, fields in disputes.items() if code in valid}
        if not disputes:
            return peers, []
        groups = ties.loc[ties.secid.isin(disputes)].groupby('secid', sort=False)
        # Keep one carrier for identical inputs without concatenating differently typed rows.
        drop = peers.secid.isin(disputes) & peers.duplicated(_KEYS)
        resolved = peers.loc[~drop].copy()
        accepted = resolved.secid.isin(disputes)
        resolved.loc[accepted, 'available_date'] = resolved.loc[accepted, 'secid'].map(groups.available_date.max())
        for name in ('ts_code', 'ann_date'):
            if name in resolved:
                resolved.loc[resolved.secid.map(groups[name].nunique(dropna=False)).gt(1), name] = pd.NA
        resolved.loc[accepted, '_vendor_digest'] = pd.NA
        resolved.loc[accepted, 'date_quality'] = 'vendor_cash_masked'
        for field in sorted({name for fields in disputes.values() for name in fields}):
            hide = resolved.secid.isin([code for code, fields in disputes.items() if field in fields])
            resolved.loc[hide, field] = float('nan')
            resolved[f'_withdrawn_{field}'] = hide
        evidence = [StatementProtection(int(str(code)), 'vendor_cash_masked', disputes[int(str(code))], group)
                    for code, group in groups]
        return resolved, evidence

    def auxiliary(self, table: str, quarters: tuple[int, ...], asof: int) -> pd.DataFrame:
        """Return observable event or segment rows without collapsing legal multiplicity."""
        if table in _CORE:
            raise ValueError(f'{table} requires statement selection')
        frames = [_announcements(table, period, asof) for period in quarters]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def statement(self, table: str, period: int, asof: int, *,
                  general_only: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Select complete rows and set aside conflicts with their original candidates."""
        return (_SELECTED.get() or FinancialPIT._statement)(self, table, period, asof, general_only)

    def _statement(self, table: str, period: int, asof: int, general_only: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
        rows = self.observations(table, period, asof)
        return self.select_observations(rows, table, period, asof, general_only=general_only)

    def select_observations(self, rows: pd.DataFrame, table: str, period: int, asof: int, *,
                            general_only: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Select from the same live observations used for this date's exclusion checks."""
        applied = rows.attrs.get('applied_versions', frozenset())
        visible_history, peers = statement_peers(rows, table, general_only)
        peers, _ = self.resolve_peers(peers, table, period, asof)
        if peers.empty:
            selected = peers.set_index(_KEYS)
            if not general_only:
                selected = self._review_fields(selected, visible_history, table, period, asof)
            selected.attrs['applied_versions'] = applied
            return selected, peers
        fields = statement_fields(peers)
        conflicts = peers.loc[peers.duplicated(_KEYS, keep=False)]
        chosen = peers.drop_duplicates(_KEYS).set_index(_KEYS).sort_index()
        blocked = chosen.index.isin(pd.MultiIndex.from_frame(conflicts[_KEYS]))
        if blocked.any():
            chosen.loc[blocked, fields] = float('nan')
        chosen['_whole_blocked'] = blocked | chosen.get('_whole_withdrawn', pd.Series(False, index=chosen.index)).eq(True)
        exclusions = _general_exclusion_days(rows) if general_only else None
        chosen = self._review_fields(chosen, visible_history, table, period, asof, general_exclusions=exclusions)
        historical = self.observations(table, period, asof, include_superseded=True)
        blanks = [field for field in fields if field in historical and chosen[field].isna().any()]
        if blanks and not historical.empty:
            counts = historical.groupby(_KEYS, sort=False)[blanks].count().reindex(chosen.index, fill_value=0)
            markers = {}
            for field in blanks:
                stale = chosen[field].isna() & counts[field].gt(0)
                if stale.any():
                    marker = f'_withdrawn_{field}'
                    markers[marker] = stale | chosen.get(marker, pd.Series(False, index=chosen.index)).eq(True)
            if markers:
                chosen = pd.concat([chosen.drop(columns=list(markers), errors='ignore'),
                                    pd.DataFrame(markers, index=chosen.index)], axis=1)
        chosen.attrs['applied_versions'] = applied
        return chosen, conflicts

    def _review_fields(self, rows: pd.DataFrame, history: pd.DataFrame, table: str, period: int, asof: int, *,
                       general_exclusions: pd.Series | None = None) -> pd.DataFrame:
        """Apply legacy corrections to their named fields on the selected statement."""
        if self.supplements is None:
            return rows
        for field in self.supplements.filing_fields(table, period):
            extra = self.supplements.field_rows(table, field, (period,))
            candidates = rows.reindex(columns=['_vendor_day', 'update_flag']).reset_index()
            candidates = candidates.assign(ann_date=candidates['_vendor_day'])
            candidates['_flag'] = pd.to_numeric(candidates.get('update_flag', -1), errors='coerce')
            allowed = self.supplements.exclude_vendor_fields(table, field, candidates)
            excluded = pd.Series(~candidates.index.isin(allowed.index), index=rows.index)
            visible = pd.DataFrame()
            if not extra.empty:
                visible = self.supplements.alias(extra.loc[extra.ann_date.le(asof)], asof)
                if general_exclusions is not None and not general_exclusions.empty:
                    boundary = visible.secid.map(general_exclusions)
                    published = visible.published_date.fillna(visible.ann_date)
                    has_statement = pd.MultiIndex.from_frame(visible[_KEYS]).isin(rows.index)
                    # A field-only correction cannot supply a competing enterprise template.
                    visible = visible.loc[boundary.isna() | (published.gt(boundary) & has_statement)]
            if not excluded.any() and visible.empty:
                continue
            if not visible.empty:
                visible = visible.loc[visible.ann_date.eq(visible.groupby(_KEYS).ann_date.transform('max'))]
                differing = visible.groupby(_KEYS)[field].nunique(dropna=False).gt(1)
                visible = visible.drop_duplicates(_KEYS).set_index(_KEYS)
                visible.loc[differing, field] = float('nan')
                if not visible.index.isin(rows.index).all():
                    missing = visible.index.difference(rows.index)
                    rows = rows.reindex(rows.index.union(missing))
                    rows.loc[missing, 'available_date'] = visible.ann_date.reindex(missing)
                    rows.loc[missing, '_vendor_day'] = visible.ann_date.reindex(missing)
                    rows.loc[missing, 'date_quality'] = 'legacy_field_evidence'
                    rows.loc[missing, '_whole_blocked'] = False
                    excluded = excluded.reindex(rows.index, fill_value=False)
                protected = rows.get('_whole_blocked', pd.Series(False, index=rows.index)).eq(True)
                evidence_days = visible.ann_date.reindex(rows.index)
                compiled = rows.get('_review_from', pd.Series(pd.NA, index=rows.index)).notna()
                synthetic = rows.get('date_quality', pd.Series('', index=rows.index)).eq('legacy_field_evidence')
                public = visible.published_date.reindex(rows.index).astype('Int64')
                event_day = public.fillna(evidence_days.astype('Int64'))
                # Delayed eligibility does not make an earlier filing a later revision.
                older_filing = public.lt(rows.published_date).fillna(False)
                newer = evidence_days.ge(rows.available_date) & ~older_filing
                same_version = event_day.eq(rows.published_date).fillna(False)
                apply = (evidence_days.notna() & (same_version | newer | excluded | synthetic) & ~protected
                         & (~compiled | evidence_days.gt(rows.available_date)))
                if excluded.any() and field in history:
                    for key in rows.index[excluded & ~protected]:
                        fallback = self._excluded_fallback(history, table, field, key)
                        if fallback is None:
                            continue
                        value, available, version = fallback
                        if pd.notna(evidence_days.loc[key]) and available <= evidence_days.loc[key]:
                            continue
                        rows.loc[key, field] = value
                        rows.loc[key, f'_field_evidence_day_{field}'] = version
                        excluded.loc[key] = False
                        apply.loc[key] = False
                rows.loc[apply, field] = visible[field].reindex(rows.index[apply]).to_numpy()
                rows.loc[apply, f'_field_evidence_day_{field}'] = event_day.loc[apply]
                excluded &= ~apply
                withdrawn = (apply & rows[field].isna()) | (evidence_days.lt(rows.available_date)
                            & visible[field].reindex(rows.index).notna() & rows[field].isna())
            else:
                withdrawn = pd.Series(False, index=rows.index)
                if excluded.any() and field in history:
                    for key in rows.index[excluded]:
                        fallback = self._excluded_fallback(history, table, field, key)
                        if fallback is not None:
                            rows.loc[key, field], _, rows.loc[key, f'_field_evidence_day_{field}'] = fallback
                            excluded.loc[key] = False
            if excluded.any():
                rows.loc[excluded, field] = float('nan')
            if (withdrawn | excluded).any():
                rows.loc[withdrawn | excluded, f'_withdrawn_{field}'] = True
        return rows

    def _excluded_fallback(self, history: pd.DataFrame, table: str, field: str, key) -> tuple[float, int, int] | None:
        """Read the latest non-excluded earlier version only when its peers agree."""
        supplements = self.supplements
        assert supplements is not None
        rows = history.loc[history.secid.eq(key[0]) & history.end_date.eq(key[1])].copy()
        flags = pd.to_numeric(rows.update_flag, errors='coerce').fillna(-1)
        rows = supplements.exclude_vendor_fields(table, field, rows.assign(ann_date=rows['_vendor_day'], _flag=flags))
        if rows.empty:
            return None
        rows = rows.loc[rows['_vendor_day'].eq(rows['_vendor_day'].max())]
        rows = rows.loc[rows._flag.eq(rows._flag.max())]
        if rows[field].nunique(dropna=False) != 1 or pd.isna(rows[field].iloc[0]):
            return None
        return float(rows[field].iloc[0]), int(rows.available_date.max()), int(rows['_vendor_day'].iloc[0])
