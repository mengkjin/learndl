"""Compare raw same-disclosure vendor candidates without selecting PIT values."""
from __future__ import annotations

from typing import TypedDict

import pandas as pd

__all__ = ['CandidateChange', 'candidate_changes']

_METADATA = {'secid', 'ts_code', 'ann_date', 'f_ann_date', 'end_date', 'comp_type', 'report_type',
             'end_type', 'update_flag'}
_SOURCES = ('ts_code', 'comp_type', 'report_type', 'ann_date', 'update_flag')


class CandidateChange(TypedDict):
    secid: int
    available_date: int
    added: list[str]
    changed: list[str]
    disappeared: list[str]
    null_and_value: list[str]
    became_null: list[str]
    multiple_values: list[str]
    sources: dict[str, list[str]]
    duplicates: int


def _top(frame: pd.DataFrame, day: str) -> pd.DataFrame:
    """Keep the highest update flag within each actual filing, before loader aliases."""
    if not {'secid', day, 'update_flag'}.issubset(frame):
        return frame.iloc[:0]
    rows = frame.loc[frame.secid.ge(0) & frame[day].notna()].copy()
    rows.index = pd.MultiIndex.from_arrays([rows.secid, pd.to_numeric(rows[day], errors='coerce')])
    rows = rows.loc[rows.index.get_level_values(1).notna()]
    flags = pd.to_numeric(rows.update_flag, errors='coerce').fillna(-1)
    return rows.loc[flags.eq(flags.groupby(level=[0, 1]).transform('max'))]


def _conflicts(rows: pd.DataFrame) -> dict[str, frozenset[float | None]]:
    if len(rows) < 2:
        return {}
    values = rows.drop(columns=list(_METADATA), errors='ignore')
    counts = values.nunique(dropna=False)
    result: dict[str, frozenset[float | None]] = {}
    for field in counts.index[counts.gt(1)]:
        candidates = frozenset(None if pd.isna(v) else float(v) for v in values[field])
        if len(candidates) > 1:
            result[str(field)] = candidates
    return result


def _lineage(rows: pd.DataFrame, field: str) -> set[tuple[str, ...]]:
    """Detect a reassigned candidate, including a swap between two earnings pairs."""
    sources = rows[[name for name in _SOURCES if name in rows]].astype(str)
    fields = ('ebit', 'ebitda') if field in ('ebit', 'ebitda') else (field,)
    for item in fields:
        if item in rows:
            sources[item] = ['null' if pd.isna(value) else str(float(value)) for value in rows[item]]
    return set(sources.itertuples(index=False, name=None))


def candidate_changes(table: str, stored: pd.DataFrame, fetched: pd.DataFrame) -> tuple[
        list[CandidateChange], pd.DataFrame, pd.DataFrame]:
    """Describe changes to tied groups and retain unchanged peers for later verification."""
    day = 'ann_date' if table == 'indicator' else 'f_ann_date'
    prior, current = _top(stored, day), _top(fetched, day)
    watched = {'income': ('ebit', 'ebitda'), 'indicator': ('invest_capital', 'roic', 'cash_ratio'),
               'balance': ('inventories',)}.get(table, ())
    tracked = [field for field in watched if field in prior and field in current]
    ties = {key for rows in (prior, current) for key in rows.index[rows.index.duplicated()]}
    # Also catch substitutions without a tie, such as a retired ticker
    # disappearing exactly when its replacement first arrives.
    if not prior.empty and not current.empty:
        left = prior.loc[~prior.index.duplicated(keep=False)]
        right = current.loc[~current.index.duplicated(keep=False)]
        common = left.index.intersection(right.index)
        for field in tracked:
            lost = left.loc[common, field].notna() & right.loc[common, field].isna()
            ties.update(common[lost])
        for field in ('ts_code', 'comp_type', 'report_type'):
            if field in left and field in right:
                changed_source = left.loc[common, field].astype(str).ne(right.loc[common, field].astype(str))
                ties.update(common[changed_source])
    changes: list[CandidateChange] = []
    groups = []
    for secid, date in sorted(ties):
        key = (secid, date)
        before = prior.loc[prior.index.isin([key])]
        after = current.loc[current.index.isin([key])]
        old = _conflicts(before)
        new = _conflicts(after)
        added = sorted(new.keys() - old.keys())
        changed = sorted(k for k in new.keys() & old.keys()
                         if old[k] != new[k] or _lineage(before, k) != _lineage(after, k))
        disappeared = sorted(old.keys() - new.keys())
        sources = {}
        for name in _SOURCES:
            prev = set(before[name].astype(str)) if name in before else set()
            now = set(after[name].astype(str)) if name in after else set()
            if now != prev and ((not before.empty and not after.empty) or len(now) > 1):
                sources[name] = sorted(now)
        became_null = [field for field in tracked if not after.empty and before[field].notna().any()
                       and after[field].isna().all()]
        duplicates = int(after.duplicated().sum())
        if not (added or changed or disappeared or became_null or sources or duplicates != int(before.duplicated().sum())):
            continue
        changes.append(CandidateChange(
            secid=int(secid), available_date=int(date), added=added, changed=changed, disappeared=disappeared,
            became_null=became_null, null_and_value=sorted(k for k, values in new.items() if None in values),
            multiple_values=sorted(k for k, values in new.items() if len(values - {None}) > 1),
            sources=sources, duplicates=duplicates))
        groups.append(key)
    return changes, prior.loc[prior.index.isin(groups)], current.loc[current.index.isin(groups)]
