"""Enumerate PIT changes in chronological order for each issuer, batching independent issuers together."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import pandas as pd

from src.proj.db.io.vendor_versions import AVAILABLE_FROM, REPLACED_FROM
from .financial_pit import FinancialPIT, _live, _raw, _valid_days, _without_preliminary, statement_history
from .financial_versions import REVIEW_EVENT_COLUMNS, review_candidates
from .free_cash_flow import FREE_CASH_FLOW_START

__all__ = ['StatementInterval', 'statement_intervals', 'invalid_observations']


@dataclass
class StatementInterval:
    """One event per participating issuer. The next event is exclusive, null means the cutoff."""
    events: pd.DataFrame
    rows: pd.DataFrame
    evidence: dict[int, list[dict]]


def _canonical(view: FinancialPIT, frame: pd.DataFrame, period: int) -> pd.Series:
    if view.supplements is None:
        return frame.secid
    return view.supplements.alias(frame[['secid']].assign(end_date=period), 99991231).secid


def invalid_observations(view: FinancialPIT, table: str, period: int, issuers: set[int] | None) -> pd.DataFrame:
    """Expose rejected vendor dates as diagnostics only. Never assign them an invented availability."""
    raw = _raw(table, period)
    if raw.empty:
        return raw
    axis = 'ann_date' if table == 'indicator' else 'f_ann_date'
    invalid = ~_valid_days(raw[axis]).ge(period).fillna(False) & raw.secid.ge(0)
    if table != 'indicator':
        invalid &= raw.report_type.astype('string').isin(['1', '5'])
    rows = raw.loc[invalid]
    return rows if issuers is None else rows.loc[_canonical(view, rows, period).isin(issuers)]


def _events(view: FinancialPIT, table: str, period: int, prepared: pd.DataFrame,
            through: int, issuers: set[int] | None) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []

    def include(frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
        if frame.empty:
            return
        keys = _canonical(view, frame, period)
        for field in columns:
            if field in frame:
                days = frame[field]
                ok = days.between(period, through).fillna(False)
                if ok.any():
                    parts.append(pd.DataFrame({'code': keys[ok].astype(int), 'start': days[ok].astype(int)}))

    include(prepared, ('available_date', REPLACED_FROM, '_until'))
    include(view.versions.period(table, period), REVIEW_EVENT_COLUMNS)
    for code, _, _, day in prepared.attrs.get('confirmed_exclusions', ()):
        include(pd.DataFrame({'secid': [code], 'available_date': [day]}), ('available_date',))
    if view.supplements is not None:
        for field in view.supplements.filing_fields(table, period):
            include(view.supplements.field_rows(table, field, (period,)), ('ann_date',))
    if not parts:
        return pd.DataFrame()
    first = pd.concat(parts).groupby('code').start.min()
    if table == 'indicator' and period >= FREE_CASH_FLOW_START:
        # Cash-flow visibility or a template switch can change the treatment of an indicator tie.
        cash = statement_history('cashflow', period, view.versions, view.supplements)
        linked = _events(view, 'cashflow', period, cash, through, issuers)
        if not linked.empty:
            parts.append(linked[['code', 'start']])
    # Auxiliary announcements can change the preliminary/official classification, even without a new statement.
    for source in ('disclosure', 'express', 'forecast'):
        raw = _raw(source, period)
        if not raw.empty:
            axis = 'actual_date' if source == 'disclosure' else 'ann_date'
            include(raw.assign(_published=_valid_days(raw[axis])), ('_published', AVAILABLE_FROM, REPLACED_FROM))
    if view.supplements is not None:
        for key in first.index:
            pair = view.supplements.issuer_transition(int(key), period)
            if pair and pair[2] <= through:
                parts.append(pd.DataFrame({'code': [int(key)], 'start': [pair[2]]}))
    events = pd.concat(parts, ignore_index=True).drop_duplicates().sort_values(['code', 'start'])
    events = events.loc[events.start.ge(events.code.map(first))].copy()
    if issuers is not None:
        events = events.loc[events.code.isin(issuers)].copy()
    events['next'] = events.groupby('code').start.shift(-1).astype('Int64')
    events['step'] = events.groupby('code').cumcount()
    return events


def statement_intervals(view: FinancialPIT, table: str, period: int, through: int, *,
                        issuers: set[int] | None = None) -> Iterator[StatementInterval]:
    """Visit all source, filing, alias and review changes, including intervals ending in a withdrawal."""
    prepared = statement_history(table, period, view.versions, view.supplements)
    events = _events(view, table, period, prepared, through, issuers)
    if events.empty:
        return
    source = _canonical(view, prepared, period)
    codes = pd.DataFrame({'raw': prepared.secid, 'code': source}).drop_duplicates().set_index('raw').code
    entries = view.versions.period(table, period)
    reviewed = set(map(int, entries.secid)) if not entries.empty else set()
    reviewed.update(int(row[0]) for row in prepared.attrs.get('confirmed_exclusions', ()))
    for _, group in events.groupby('step', sort=True):
        points = group.set_index('code')
        days = source.map(points.start)
        rows = _live(prepared, days)
        rows = _without_preliminary(rows, period, codes.map(points.start))
        owners = source.loc[rows.index]
        pieces = [rows.loc[~owners.isin(reviewed)]]
        evidence: dict[int, list[dict]] = {}
        for issuer in sorted(reviewed.intersection(points.index)):
            day = int(str(points.at[issuer, 'start']))
            observed = rows.loc[owners.eq(issuer)]
            live = view.apply_reviews(prepared, observed, table, period, day, only_issuer=issuer)
            premature = live.attrs.get('premature_versions', ())
            if premature:
                evidence[issuer] = prepared.loc[list(premature)].to_dict('records')
            if not entries.empty:
                active = entries.loc[entries.secid.eq(issuer) & entries.eligible_from.le(day)]
                if 'eligible_until' in active:
                    active = active.loc[active.eligible_until.isna() | active.eligible_until.gt(day)]
                for record in active.to_dict('records'):
                    key = (issuer, period, int(record['vendor_date']), int(record['available_date']))
                    if key not in live.attrs.get('applied_versions', ()):
                        record['candidates'] = '|'.join(review_candidates(record, day))
                        evidence.setdefault(issuer, []).append(record)
                if issuer in evidence:
                    evidence[issuer].extend(observed.drop(index=list(premature), errors='ignore').to_dict('records'))
            if not live.empty:
                pieces.append(live)
        visible = [piece for piece in pieces if not piece.empty]
        live = pd.concat(visible, ignore_index=True) if visible else pieces[0].copy()
        # The two ticker aliases always form one equivalence class. Keep the original code in ts_code.
        live['secid'] = _canonical(view, live, period)
        yield StatementInterval(points, live, evidence)
