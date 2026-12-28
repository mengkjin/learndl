"""Audit issuer-level PIT intervals before any isolated factor worker starts."""
from __future__ import annotations

from collections import Counter
from datetime import date, timedelta
from functools import lru_cache
from typing import TYPE_CHECKING

import pandas as pd

from src.data.loader.financial_pit import FinancialPIT, financial_pit_cache, statement_fields, statement_peers
from src.data.loader.financial_timeline import invalid_observations, statement_intervals
from src.data.loader.financial_versions import source_row_digest

if TYPE_CHECKING:
    from src.ops.financial_pit_types import Issue

__all__ = ['audit_period']


@lru_cache(maxsize=8192)
def _offset(day: int, by: int) -> int:
    return int((date.fromisoformat(str(day)) + timedelta(days=by)).strftime('%Y%m%d'))


def _payload(row: dict) -> dict:
    return {str(key): value.isoformat() if isinstance(value, date) else value
            for key, value in row.items() if pd.notna(value)}


def _collapse(issues: list[Issue]) -> list[Issue]:
    """Combine adjacent unchanged observations, then combine modes with identical intervals."""
    intervals: dict[tuple, Issue] = {}
    merged: list[Issue] = []
    for item in sorted(issues, key=lambda x: x['from']):
        key = (item['secid'], item['kind'], item['blocking'], tuple(item['fields']), tuple(item['candidates']), tuple(item['modes']))
        prior = intervals.get(key)
        if prior and _offset(prior['through'], 1) == item['from']:
            prior['through'] = item['through']
        else:
            merged.append(item)
            intervals[key] = item
    combined: dict[tuple, Issue] = {}
    for item in merged:
        key = (item['secid'], item['kind'], item['blocking'], item['from'], item['through'], tuple(item['fields']),
               tuple(item['candidates']))
        if key in combined:
            combined[key]['modes'].extend(item['modes'])
        else:
            combined[key] = item
    return list(combined.values())


def audit_period(view: FinancialPIT, table: str, period: int, through: int, *,
                 issuers: set[int] | None = None) -> tuple[list[Issue], dict[str, int]]:
    """Scan all eligible versions, regardless of factor use, stock pool or the old protection list."""
    counts: Counter[str] = Counter()
    issues: list[Issue] = []
    seen: dict[str, set[int]] = {'standard': set(), 'general': set()}
    with financial_pit_cache():
        invalid = invalid_observations(view, table, period, issuers)
        if not invalid.empty:
            for key, group in invalid.groupby('secid'):
                records = group.to_dict('records')
                issues.append({
                    'table': table, 'period': period, 'secid': int(str(key)), 'from': through, 'through': through,
                    'kind': 'invalid_date', 'blocking': False, 'modes': ['source'],
                    'fields': ['ann_date' if table == 'indicator' else 'f_ann_date'],
                    'candidates': [source_row_digest(r) for r in records], 'rows': [_payload(r) for r in records],
                })
        for wave in statement_intervals(view, table, period, through, issuers=issuers):
            events = wave.events
            counts['intervals'] += len(events)

            def add(code: int, kind: str, modes: list[str], fields: list[str], rows: list[dict], *,
                    blocking: bool = True) -> None:
                start, end = int(str(events.at[code, 'start'])), events.at[code, 'next']
                pair = view.supplements.issuer_transition(code, period) if view.supplements else None
                issues.append({
                    'table': table, 'period': period, 'secid': pair[0] if pair and start < pair[2] else code,
                    'from': start, 'through': through if pd.isna(end) else _offset(int(str(end)), -1),
                    'kind': kind, 'modes': modes, 'fields': fields, 'blocking': blocking,
                    'candidates': [source_row_digest(row) for row in rows], 'rows': [_payload(row) for row in rows],
                })

            for code, records in wave.evidence.items():
                add(code, 'evidence', ['standard'], ['_vendor_digest'], records)
            for general in ((False, True) if table in ('income', 'cashflow') else (False,)):
                mode = 'general' if general else 'standard'
                _, peers = statement_peers(wave.rows, table, general)
                peers, protections = view.resolve_peers(peers, table, period, events.start)
                for review in protections:
                    add(review.secid, review.kind, [mode], list(review.fields),
                        review.rows.to_dict('records'), blocking=False)
                duplicate = peers.duplicated(['secid', 'end_date'], keep=False)
                current = set(map(int, peers.secid))
                for code in sorted(seen[mode].intersection(events.index) - current):
                    # A template change can legitimately move a firm out of the general-company subset.
                    add(code, 'missing', [mode], [], [], blocking=not general)
                seen[mode].update(current)
                hidden = peers.get('_whole_withdrawn', pd.Series(False, index=peers.index)).eq(True).fillna(False)
                if not general and hidden.any():
                    for row in peers.loc[hidden].to_dict('records'):
                        kind = 'quarantined' if row.get('date_quality') == 'quarantined' else 'withdrawn'
                        add(int(row['secid']), kind, [mode], [], [row], blocking=False)
                counts[mode + '_unique'] += int((~duplicate & ~hidden).sum())
                if not duplicate.any():
                    continue
                conflicts = peers.loc[duplicate]
                fields = statement_fields(conflicts)
                for code, group in conflicts.groupby('secid', sort=True):
                    records = group.to_dict('records')
                    different = [f for f in fields if len({r[f] if pd.notna(r[f]) else None for r in records}) > 1]
                    add(int(str(code)), 'conflict', [mode], different, records)
    return _collapse(issues), dict(counts)
