"""Record the changing contents of complete Tushare financial downloads."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import timedelta
from functools import lru_cache

import numpy as np
import pandas as pd
import polars as pl
from numpy.typing import NDArray
from pandas.api.types import infer_dtype

from src.proj import PATH
from src.proj.db.io.vendor_versions import (
    AVAILABLE_FROM, DOWNLOADED_AT, LEGACY_ROW, OBSERVED_UNTIL, REPLACED_FROM,
    VERSION_COLUMNS, version_columns,
)

__all__ = ['FinancialSnapshot', 'daily_financial_download', 'record_snapshot', 'vendor_row_hashes', 'invalid_filing_dates',
           'financial_issuer_aliases', 'VendorDelta', 'vendor_delta']

_BATCH_DAY: ContextVar[int | None] = ContextVar('financial_daily_batch_day', default=None)
_STATEMENTS = frozenset(('income', 'balance', 'cashflow'))
_EVENT_KEYS = {
    'dividend': ('ann_date', 'div_proc', 'imp_ann_date', 'ex_date'),
    'disclosure': ('ann_date', 'actual_date'),
    'mainbz': ('bz_code', 'bz_item', 'curr_type'),
}
_LOCAL = {*VERSION_COLUMNS, '_retained_disclosure'}
_IDENTIFIERS = ('ts_code', 'ann_date', 'f_ann_date', 'end_date', 'update_flag', 'end_type', 'comp_type', 'report_type')


@contextmanager
def daily_financial_download(day: int):
    """Identify downloads completed in the daily data phase before calculations."""
    token = _BATCH_DAY.set(day)
    try:
        yield
    finally:
        _BATCH_DAY.reset(token)


@dataclass(frozen=True)
class VendorDelta:
    """Changed observations, with scope reduction allowed only after exact peer verification."""

    removed: pd.DataFrame
    added: pd.DataFrame
    verified: bool = False

    def affected(self, before: pd.DataFrame, after: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Keep every candidate of an affected security, including unchanged rows."""
        if not self.verified or 'secid' not in before or 'secid' not in after:
            return before, after
        codes = pd.concat([self.removed.secid, self.added.secid]).unique()
        return before.loc[before.secid.isin(codes)], after.loc[after.secid.isin(codes)]


@dataclass(frozen=True)
class FinancialSnapshot:
    """Result of comparing a complete download with the previously observed rows."""

    rows: pd.DataFrame
    added: int
    disappeared: int
    held: int
    delta: VendorDelta | None = None


def _business_columns(rows: pd.DataFrame) -> list[str]:
    names = sorted(name for name in rows.columns if name not in _LOCAL | {'secid'})
    # Some historical fixtures and imported partitions lack the provider ticker.
    if 'ts_code' not in names and 'secid' in rows:
        names.append('secid')
    return names


def vendor_row_hashes(rows: pd.DataFrame) -> pd.Series:
    """Stable historical evidence format, including missing and text values."""
    names = _business_columns(rows)
    normalized = {
        name: rows[name].astype('string').str.replace(r'(?<=\d)\.0$', '', regex=True)
        if pd.api.types.is_numeric_dtype(rows[name]) else rows[name].astype('string')
        for name in names
    }
    if not names:
        return pd.Series(0, index=rows.index, dtype='uint64')
    return pd.util.hash_pandas_object(pd.DataFrame(normalized, index=rows.index), index=False)


def _occurrences(digests: pd.Series) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays([digests, digests.groupby(digests).cumcount()])


def _typed_rows(frame: pd.DataFrame) -> pl.DataFrame | None:
    """Allow lossless types only. The historical text comparison distinguishes signed zero."""
    for name, dtype in frame.dtypes.items():
        if dtype.kind in 'iub' or isinstance(dtype, pd.StringDtype):
            continue
        if dtype.kind == 'f' and dtype.itemsize in (4, 8):
            values = frame[name].to_numpy(dtype='float64', na_value=np.nan)
            if np.any((values == 0) & np.signbit(values)):
                return None
        elif dtype.kind != 'O' or infer_dtype(frame[name], skipna=True) not in ('string', 'empty'):
            return None
    return pl.from_pandas(frame)


def _match_rows(left: pd.DataFrame, right: pd.DataFrame) -> tuple[NDArray[np.intp], NDArray[np.bool_], bool]:
    """Pair equal occurrences in order. Polars hashes only propose pairs and are never persisted."""
    names = _business_columns(left)
    if names and not left.empty and not right.empty:
        try:
            prior = _typed_rows(left[names])
            current = _typed_rows(right[names])
            if prior is not None and current is not None and prior.schema == current.schema:
                old = _occurrences(prior.hash_rows().to_pandas())
                new = _occurrences(current.hash_rows().to_pandas())
                positions = old.get_indexer(new)
                matched = positions >= 0
                if prior[positions[matched]].equals(current[np.flatnonzero(matched)], null_equal=True):
                    # secid is local when ts_code is supplied. A mapping change requires full candidate review.
                    verified = ('secid' in left and 'secid' in right and
                                left.secid.iloc[positions[matched]].reset_index(drop=True).equals(
                                    right.secid.loc[matched].reset_index(drop=True)))
                    return positions, ~old.isin(new), verified
        except (pl.exceptions.PolarsError, TypeError, ValueError, OverflowError):
            pass
    old = _occurrences(vendor_row_hashes(left))
    new = _occurrences(vendor_row_hashes(right))
    return old.get_indexer(new), ~old.isin(new), False


def vendor_delta(left: pd.DataFrame, right: pd.DataFrame) -> VendorDelta:
    """Compare raw observations, preserving the original schema-change evidence policy."""
    if set(left) != set(right) or left.empty or right.empty:
        return VendorDelta(left, right)
    positions, missing, verified = _match_rows(left, right)
    return VendorDelta(left.loc[missing], right.loc[positions < 0], verified)


def _keys(table: str, rows: pd.DataFrame, aliases: dict[int, int]) -> pd.MultiIndex:
    fields = _EVENT_KEYS.get(table, ('f_ann_date', 'report_type', 'comp_type', 'end_type')
                             if table in _STATEMENTS else ('ann_date',))
    values = rows.reindex(columns=['end_date', *fields]).astype('string').fillna('')
    values['issuer'] = _known_issuers(rows, aliases).astype('string').fillna('')
    return pd.MultiIndex.from_frame(values)


def _known_issuers(rows: pd.DataFrame, issuer_aliases: dict[int, int]) -> pd.Series:
    if 'secid' not in rows:
        return rows.get('ts_code', pd.Series(pd.NA, index=rows.index, dtype='string'))
    secid = rows.secid.replace(issuer_aliases)
    return secid.astype('string').where(secid.ge(0), rows.get('ts_code'))


@lru_cache(maxsize=1)
def financial_issuer_aliases() -> dict[int, int]:
    """Recognize earlier supplier codes when recording a later acquisition."""
    path = PATH.resource / 'default_data' / 'mapping' / 'financial' / 'issuer_history.csv'
    if not path.is_file():
        return {}
    codes = pd.read_csv(path, usecols=['old_code', 'new_code'])
    return {int(old): int(new) for old, new in zip(codes.old_code, codes.new_code, strict=True)}


def _in_scope(rows: pd.DataFrame, scope: tuple[str, int, int]) -> pd.Series:
    column, start, end = scope
    return pd.to_numeric(rows[column], errors='coerce').between(start, end).fillna(False)


def _local_available_day(observed: pd.Timestamp) -> int:
    local = observed.tz_convert('Asia/Shanghai').date()
    today = int(local.strftime('%Y%m%d'))
    return today if _BATCH_DAY.get() == today else int((local + timedelta(days=1)).strftime('%Y%m%d'))


def invalid_filing_dates(table: str, rows: pd.DataFrame, report_period: int | None = None) -> pd.Series:
    """Flag missing or impossible dates on actual statements only."""
    if table not in _STATEMENTS | {'indicator'} or rows.empty:
        return pd.Series(False, index=rows.index)
    source = 'ann_date' if table == 'indicator' else 'f_ann_date'
    published = pd.to_datetime(rows[source].astype('string'), format='%Y%m%d', errors='coerce')
    periods = rows.get('end_date', pd.Series(report_period, index=rows.index, dtype='Int64'))
    period = pd.to_datetime(periods.astype('string'), format='%Y%m%d', errors='coerce')
    return published.isna() | period.isna() | published.lt(period)


def _legacy_filing_mask(table: str, rows: pd.DataFrame, invalid: pd.Series) -> pd.Series:
    """Use originals for the gaps before current consolidated statements."""
    if table not in _STATEMENTS or rows.empty or 'report_type' not in rows:
        return ~invalid
    types = rows.report_type.astype('string')
    dates = pd.to_numeric(rows.f_ann_date, errors='coerce')
    issuers = _known_issuers(rows, {})
    first = dates.where(types.eq('1') & ~invalid).groupby(issuers).transform('min')
    return (~invalid & (~types.eq('5') | dates.lt(first))).fillna(False)


def record_snapshot(table: str, stored: pd.DataFrame, fetched: pd.DataFrame, observed: pd.Timestamp,
                    issuer_aliases: dict[int, int] | None = None, *,
                    confirmed_scope: tuple[str, int, int] | None = None,
                    report_period: int | None = None) -> FinancialSnapshot | None:
    """Append changed rows and record what vanished in this complete download.

    A disappearance stops an episode in the supplier's observed snapshot. Only
    a newly arrived peer of the same filing replaces a previously usable value.
    """
    if fetched.empty or observed.tzinfo is None:
        raise ValueError('Recording a financial snapshot requires complete rows and a zoned timestamp')
    from_day = _local_available_day(observed)
    if not stored.columns.empty:
        missing = set(stored.columns).difference(fetched.columns, _LOCAL)
        if missing:
            raise ValueError(f'{table}: download omitted columns {sorted(missing)}')
    current = version_columns(stored.reset_index(drop=True))
    fresh = fetched.drop(columns=list(VERSION_COLUMNS), errors='ignore').reset_index(drop=True)
    reusable = confirmed_scope is None and set(current).difference(_LOCAL) == set(fresh)
    source_types_changed = False
    for field in _IDENTIFIERS:
        if field in fresh and field in current and fresh[field].dtype != current[field].dtype:
            # Identifier normalization can treat a literal text suffix differently from raw evidence.
            for data in (current, fresh):
                if pd.api.types.is_numeric_dtype(data[field]):
                    # Raw source annotations distinguish a numeric 1.0 from the string "1".
                    source_types_changed = True
                elif data[field].astype('string').str.endswith('.0').any():
                    reusable = False
            current[field] = current[field].astype('string').str.removesuffix('.0')
            fresh[field] = fresh[field].astype('string').str.removesuffix('.0')
    invalid = invalid_filing_dates(table, fresh, report_period)
    legacy = _legacy_filing_mask(table, fresh, invalid).to_numpy(dtype=bool)
    present = current.loc[current[OBSERVED_UNTIL].isna()]
    # Compare on a common schema even when several new vendor fields were added.
    names = sorted(set(fresh.columns).union(present.columns).difference(VERSION_COLUMNS))
    new_positions, missing_mask, verified = _match_rows(present.reindex(columns=names), fresh.reindex(columns=names))
    matched = new_positions >= 0
    added = fresh.loc[~matched].copy()
    missing_ids = present.index[missing_mask]
    matched_ids = present.index[new_positions[matched]]
    matched_flags = legacy[matched]
    if confirmed_scope is not None:
        confirmations = _in_scope(fresh, confirmed_scope).to_numpy(dtype=bool)[matched]
        matched_ids, matched_flags = matched_ids[confirmations], matched_flags[confirmations]
        missing_ids = missing_ids[_in_scope(current.loc[missing_ids], confirmed_scope)]
    needs_flags = not (current.loc[matched_ids, LEGACY_ROW].to_numpy(dtype=bool) == matched_flags).all()
    current.loc[matched_ids, LEGACY_ROW] = matched_flags
    if '_retained_disclosure' in current:
        confirmed = current.loc[matched_ids, '_retained_disclosure'].eq(True)
        needs_flags |= bool(confirmed.any())
        current.loc[confirmed.index[confirmed], '_retained_disclosure'] = False
    current.loc[missing_ids, OBSERVED_UNTIL] = observed
    scheduled = current[REPLACED_FROM]
    removed = current.loc[current[OBSERVED_UNTIL].notna() & (scheduled.isna() | scheduled.gt(from_day))]
    added = version_columns(added)
    aliases = issuer_aliases or {}
    if not added.empty:
        added[DOWNLOADED_AT] = observed
        added[LEGACY_ROW] = legacy[added.index]
        if not current.empty:
            issuers = _known_issuers(added, aliases)
            known = issuers.notna() & issuers.isin(_known_issuers(current, aliases).dropna())
            if table == 'indicator':
                known = issuers.notna()
            added.loc[known, AVAILABLE_FROM] = from_day
    if confirmed_scope is not None:
        replaced = removed.index[_in_scope(removed, confirmed_scope)]
    else:
        # Invalid early filings can be kept for evidence without retiring a usable candidate.
        replacements = added.loc[~invalid.reindex(added.index)]
        replaced = removed.index[_keys(table, removed, aliases).isin(_keys(table, replacements, aliases))]
        if '_retained_disclosure' in removed:
            replaced = replaced.union(removed.index[removed['_retained_disclosure'].eq(True)])
    if (added.empty and len(missing_ids) == 0 and len(replaced) == 0
            and not needs_flags and set(names).issubset(stored.columns)):
        return None
    current.loc[replaced, REPLACED_FROM] = current.loc[replaced, AVAILABLE_FROM].fillna(from_day).clip(lower=from_day)
    history = pd.concat([current, added], ignore_index=True) if not current.empty else added.reset_index(drop=True)
    delta = None
    if reusable:
        # Select from the original frames, before identifier normalization or local metadata additions.
        delta = VendorDelta(stored.iloc[missing_ids].drop(columns=list(_LOCAL), errors='ignore'),
                            fetched.loc[~matched].drop(columns=LEGACY_ROW, errors='ignore'),
                            verified and not source_types_changed)
    return FinancialSnapshot(history, len(added), len(missing_ids), len(missing_ids.difference(replaced)), delta)
