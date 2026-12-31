"""
Financial statement data access singletons for the Chinese A-share universe.

Provides point-in-time (announcement-date aware) access to quarterly financial
statements and computed transformations (TTM, QoQ, YoY).

Singletons exported
-------------------
- ``INDI`` : ``IndicatorDataAccess`` — per-share and ratio indicators
- ``BS``   : ``BalanceSheetAccess`` — balance sheet data
- ``CF``   : ``CashFlowAccess`` — cash-flow statement data
- ``IS``   : ``IncomeStatementAccess`` — income statement data
- ``FINA`` : ``FinancialDataAccess`` — dividend, disclosure, forecast tables

``FinData`` provides an expression-based DSL for composing multi-statement
financial ratios (e.g. ``'is@revenue@ttm / bs@total_assets@acc'``).
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
from pandas.api.indexers import BaseIndexer
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import lru_cache, wraps
from collections.abc import Callable

from typing import Any , Literal , TypeAlias , get_args
from src.shared.class_property import class_property
from src.proj import CALENDAR, DB, Logger, PATH
from src.data.util import DFCollection, INFO

from .access import DateDataAccess
from .financial_earnings import earnings_review, identify_profit_rows, reviewed_profit_row
from .financial_reconciliation import (
    DEPRECIATION, EARNINGS_EVIDENCE, EARNINGS_START, calculated_earnings, corroborate_income,
    corroborated_values, indicator_candidates, statement_for, uses_period_end_shares,
)
from .financial_supplements import FinancialSupplements
from .financial_templates import STATEMENT_CHECKS, corroborate_statement
from .financial_pit import FinancialPIT, financial_pit_cache, statement_fields
from .financial_versions import (
    active_financial_versions, apply_vendor_availability_floors, canonical_dates, exclude_vendor_versions,
    source_row_digest, vendor_availability_floors, vendor_exclusions,
)
from src.proj.db.io.vendor_versions import AVAILABLE_FROM, LEGACY_ROW, REPLACED_FROM, VERSION_COLUMNS, legacy_rows
from .free_cash_flow import (
    CASH_FIELDS, FREE_CASH_FLOW_START, INCOME_EVIDENCE, INCOME_FIELDS, free_cash_flow, resolve_input_tie,
)

__all__ = [
    'ANN_DATA_COLS', 'FSType', 'FsOper', 'FsCat', 'QoQMethod', 'YoyMethod',
    'BalanceSheetAccess', 'CashFlowAccess', 'FDataAccess', 'FinancialDataAccess', 'IncomeStatementAccess',
    'IndicatorDataAccess',
    'INDI' , 'BS' , 'CF' , 'IS' , 'FINA' , 'FinData' , 'DiffMethod', 'QtrMethod', 'financial_observation_cache',
    'strict_financial_history', 'frozen_financial_replay', 'uses_frozen_financial_replay', 'financial_replay_v2_inputs',
    'financial_replay_legacy_inputs',
    'uses_legacy_financial_inputs',
    'uses_strict_financial_history', 'financial_disclosure_blocked', 'prior_financial_selection', 'financial_conflict_context',
    'financial_conflict_recorder', 'mask_unresolved_latest', 'financial_change', 'report_free_cash_coverage',
]

ANN_DATA_COLS : tuple[str,...] = ('f_ann_date' , 'ann_date')
FSType : TypeAlias = Literal['is' , 'cf' , 'indi' , 'bs'] 
FsOper : TypeAlias = Literal['ttm' , 'qtr' , 'acc' , 'yoy' , 'qoq']
FsCat : TypeAlias = Literal['latest' , 'hist']
QtrMethod : TypeAlias = Literal['diff' , 'exact']
QoQMethod : TypeAlias = Literal['qtr' , 'ttm' , 'acc']
YoyMethod : TypeAlias = Literal['qtr' , 'ttm' , 'acc']
DiffMethod : TypeAlias = Literal['pct' , 'diff']

_PIT_KEYS = ['secid', 'end_date']
_COMPUTED_EARNINGS = ('computed_ebit', 'computed_ebitda')
_INCOME_CHECKS = ('ebit', 'ebitda', 'core_rd_exp', 'rd_exp')
_PIT_BLOCKED = 'financial_pit_blocked'
_DISCLOSURE_BLOCKED = 'financial_disclosure_blocked'
_ESTIMATED = 'financial_history_estimated'
_EXCLUDED_DATES = 'financial_history_exclusions'
_LATEST_PERIODS = 'financial_latest_periods'
_TRACE_LATEST_PERIODS: ContextVar[bool] = ContextVar('trace_financial_latest_periods', default=False)
_LEGACY_HISTORY: ContextVar[bool] = ContextVar('legacy_financial_history', default=False)
_FROZEN_REPLAY: ContextVar[bool] = ContextVar('frozen_financial_replay', default=False)
_V2_INPUTS: ContextVar[bool] = ContextVar('financial_replay_v2_inputs', default=False)
_LEGACY_PARTITIONS: ContextVar[dict[tuple[type, str], DFCollection] | None] = ContextVar(
    'legacy_financial_partitions', default=None)
_SELECTION: ContextVar[str] = ContextVar('financial_selection', default='current')


def _current_rules() -> bool:
    return not _FROZEN_REPLAY.get() and _SELECTION.get() == 'current'


def _original_rules() -> bool:
    return _FROZEN_REPLAY.get() or _SELECTION.get() == 'server'


# Other indicator levels (e.g. bps and leverage) have no YTD reset.
_YTD_INDICATORS = frozenset((
    'profit_dedt', 'gross_margin', 'fcff', 'fcfe', 'ocfps', 'eps', 'diluted2_eps', 'revenue_ps',
    'total_revenue_ps', 'extra_item', 'ebit', 'ebitda', 'roic',
))
_FREE_CASH_FIELDS = frozenset(('fcf', 'fcff', 'fcfe'))
_ESTIMABLE_INDICATORS = frozenset(('profit_dedt', 'gross_margin', 'ocfps'))
_NO_FINANCIAL_INTERPOLATION = frozenset((*_INCOME_CHECKS, *_COMPUTED_EARNINGS, *_FREE_CASH_FIELDS))


def _estimate_basis(table: str, field: str, method: QtrMethod) -> bool:
    """Permit historical estimates for cumulative flows used by research queries."""
    return method == 'diff' and (
        (table == 'income' and field not in (*_INCOME_CHECKS, *_COMPUTED_EARNINGS))
        or (table == 'cashflow' and field not in _FREE_CASH_FIELDS)
        or (table == 'indicator' and field in _ESTIMABLE_INDICATORS)
    )


_CONFLICT_CONTEXT: ContextVar[tuple[str, int]] = ContextVar('financial_conflict_context', default=('', 0))


type _Recorder = Callable[[str, tuple[str, ...], str, int, int, pd.DataFrame], str | None]
_RECORDER: ContextVar[_Recorder | None] = ContextVar('financial_conflict_recorder', default=None)
_FACTOR_DAY: ContextVar[int] = ContextVar('financial_factor_day', default=0)


@contextmanager
def financial_conflict_recorder(recorder: _Recorder):
    """Capture actual selection failures independently of warning suppression."""
    token = _RECORDER.set(recorder)
    try:
        yield
    finally:
        _RECORDER.reset(token)


@contextmanager
def financial_conflict_context(factor: str = '', boundary: int = 0, *, factor_day: int = 0):
    """Track impacted factor or explicit evidence boundary."""
    token = _CONFLICT_CONTEXT.set((factor, boundary))
    trading = _FACTOR_DAY.set(factor_day)
    try:
        yield
    finally:
        _CONFLICT_CONTEXT.reset(token)
        _FACTOR_DAY.reset(trading)


def _blocked_candidates(table: str, field: str, secid: int, period: int, day: int, candidates: pd.DataFrame,
                        cutoff: int) -> None:
    values = _candidate_values(candidates[field])
    details = ''
    if field == '_whole_row' and '_whole_fields' in candidates:
        details = f' fields={candidates["_whole_fields"].iloc[0]}'
    record = _RECORDER.get()
    if record is not None and _SELECTION.get() == 'current':
        factor, _ = _CONFLICT_CONTEXT.get()
        reason = record(f'{table}/{field}/{secid}/{period}/{day}', values, factor, _FACTOR_DAY.get(), cutoff, candidates)
        if reason:
            _emit_conflict(table, field, secid, period, day, values, *_CONFLICT_CONTEXT.get(), reason, details=details)
            return
    if details and _SELECTION.get() == 'current':
        _emit_conflict(table, field, secid, period, day, values, *_CONFLICT_CONTEXT.get(), details=details)
    else:
        _warn_pit_conflict(table, field, secid, period, day, values)


def _warn_pit_conflict(table: str, val: str, secid: int, end_date: int, announced: int, values: tuple[str, ...]):
    if _SELECTION.get() == 'current':
        _emit_conflict(table, val, secid, end_date, announced, values, *_CONFLICT_CONTEXT.get())


@lru_cache(maxsize=8192)
def _last_candidates(table: str, field: str, secid: int, period: int, day: int,
                     factor: str, boundary: int, archived: bool) -> list[str]:
    return []


def _emit_conflict(table: str, val: str, secid: int, end_date: int, announced: int,
                   values: tuple[str, ...], factor: str, boundary: int, reason: str | None = None, *,
                   details: str = '') -> None:
    previous = _last_candidates(table, val, secid, end_date, announced, factor, boundary, reason is not None)
    observation = (reason or '', *values)
    if tuple(previous) == observation:
        return
    previous[:] = observation
    if reason == 'known':
        return
    context = (f' asof={boundary}' if boundary else '') + (f' factor={factor}' if factor else '')
    if reason:
        context += f' review={reason}'
    Logger.warning(f'Financial PIT conflict {table}/{val} secid={secid} end={end_date} ann={announced} '
                   f'candidates={values}{details}{context}')


def _candidate_values(values: pd.Series) -> tuple[str, ...]:
    return tuple(sorted({'null' if pd.isna(value) else str(value) for value in values}))


class _QuarterWindow(BaseIndexer):
    """Rolling bounds for a rectangular panel laid out in security-major order."""

    def __init__(self, quarter_count: int, size: int):
        super().__init__(window_size=size)
        self.window_size = size
        self.quarter_count = quarter_count

    def get_window_bounds(self, num_values=0, min_periods=None, center=None, closed=None, step=None):
        end = np.arange(1, num_values + 1, dtype=np.int64)
        start = ((end - 1) // self.quarter_count) * self.quarter_count
        return np.maximum(start, end - self.window_size), end


def _resolve_pit_tie(candidates: pd.DataFrame, visible: pd.DataFrame) -> pd.DataFrame:
    """Narrow same-day candidates using dated identity and earlier same-period filings."""
    if 'ts_code' in candidates and candidates['ts_code'].nunique(dropna=False) > 1:
        day = int(candidates['ann_date'].iloc[0])
        desc = INFO.get_desc(day, set_index=False)
        if 'ts_code' in desc:
            codes = desc.loc[desc.secid.eq(candidates.secid.iloc[0]), 'ts_code'].dropna().unique()
            match = candidates.loc[candidates.ts_code.isin(codes)]
            if len(codes) == 1 and not match.empty:
                candidates = match
    if 'comp_type' in candidates and candidates['comp_type'].nunique(dropna=False) > 1:
        earlier = visible.loc[visible.ann_date.lt(candidates.ann_date.iloc[0])]
        if '_until' in earlier:
            # Recovered metadata is normalized, never independent evidence for resolving vendor ties.
            earlier = earlier.loc[earlier['_until'].isna()]
        if 'ts_code' in candidates and candidates.ts_code.nunique(dropna=False) == 1:
            earlier = earlier.loc[earlier.ts_code.eq(candidates.ts_code.iloc[0])]
        earlier = earlier.loc[earlier.ann_date.eq(earlier.ann_date.max())]
        earlier = earlier.loc[earlier['_flag'].eq(earlier['_flag'].max())]
        types = earlier['comp_type'].unique()
        if len(types) == 1 and pd.notna(types[0]):
            match = candidates.loc[candidates.comp_type.eq(types[0])]
            if not match.empty:
                candidates = match
    return candidates


def _with_opening_capital(group: pd.DataFrame, date: int, period: int) -> pd.DataFrame:
    """Use the previous annual filing as visible at the cutoff, without interpolation."""
    year_end = (period // 10000 - 1) * 10000 + 1231
    annual = _prepare_filings(INDI, (year_end,), 'indicator', 'invest_capital', missing_field_ok=True)
    if annual.empty:
        return group
    if INDI.supplements is not None:
        annual = INDI.supplements.alias(annual, date)
    annual = annual.loc[annual.secid.isin(group.secid)]
    visible = _select_pit_rows(annual, 'invest_capital', date, 'indicator')
    return group.assign(opening_capital=group.secid.map(visible.invest_capital.droplevel('end_date')))


def _with_closing_capital(group: pd.DataFrame, date: int, period: int, income: pd.DataFrame) -> pd.DataFrame:
    """Check the entire issuer group before testing either ROIC candidate."""
    if 'invest_capital' not in group or not group.secid.between(920000, 929999).any():
        return group
    closing = group.invest_capital.copy()
    disputed = group.groupby('secid').invest_capital.transform('nunique', dropna=False).gt(1)
    if INDI.supplements is not None:
        extra = INDI.supplements.field_rows('indicator', 'invest_capital', (period,))
        if not extra.empty:
            disputed |= group.secid.isin(INDI.supplements.alias(extra, date).secid)
    if disputed.any():
        rows = _prepare_filings(INDI, (period,), 'indicator', 'invest_capital', missing_field_ok=True)
        closing.loc[disputed] = np.nan
        if not rows.empty:
            if INDI.supplements is not None:
                rows = INDI.supplements.alias(rows, date)
            rows = rows.loc[rows.secid.isin(group.loc[disputed, 'secid'])]
            visible = _select_pit_rows(rows, 'invest_capital', date, 'indicator')
            closing.loc[disputed] = group.loc[disputed, 'secid'].map(visible.invest_capital.droplevel('end_date'))
    group = group.assign(_closing=closing, _verified_ratio=False)
    if 'ebit' in group:
        # A different EBIT may belong to a restatement. Preserve a previously
        # unique ratio only if the independent closing balance confirms its row.
        grouped = group.groupby('secid')
        mixed = (group.secid.between(920000, 929999) & closing.notna()
                 & grouped.ebit.transform('nunique').eq(2)
                 & grouped.invest_capital.transform('nunique').eq(2))
        if mixed.any():
            with prior_financial_selection():
                original = group.loc[mixed].drop(columns=['_closing', 'opening_capital'], errors='ignore')
                original = _with_opening_capital(original, date, period)
                known = corroborated_values(original, 'roic', date, income)
            if not known.empty:
                group['_verified_ratio'] = group.roic.eq(group.secid.map(known))
    return group


def _latest_filings(rows: pd.DataFrame, date: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep all top-priority candidates and the visible history needed to break ties."""
    available = 'available_date' if 'available_date' in rows else 'ann_date'
    visible = rows[available].le(date) & rows.secid.ge(0)
    if '_review_from' in rows:
        visible &= rows['_review_from'].isna() | rows['_review_from'].le(date)
    rows = rows.loc[visible]
    if FDataAccess.supplements is not None:
        rows = FDataAccess.supplements.alias(rows, date)
    if '_flag' not in rows:
        rows = rows.assign(_flag=pd.to_numeric(rows['update_flag'], errors='coerce').fillna(-1))
    # Expired values still establish that a later blank superseded a number.
    active = rows.loc[~rows['_until'].between(1, date).fillna(False)] if '_until' in rows else rows
    if '_vendor_order' in active:
        order = active['_vendor_order'].fillna(active[available])
    else:
        order = active[available]
    latest = active.loc[order.eq(order.groupby([active[key] for key in _PIT_KEYS], sort=False).transform('max'))]
    latest = latest.loc[latest['_flag'].eq(latest.groupby(_PIT_KEYS, sort=False)['_flag'].transform('max'))]
    return rows, latest


def _vendor_availability(rows: pd.DataFrame) -> pd.DataFrame:
    """Keep the supplier's ordering date separate from the time we learned the row."""
    if AVAILABLE_FROM not in rows:
        return rows
    return rows.assign(_vendor_order=rows.available_date, _until=rows[REPLACED_FROM],
                       available_date=rows.available_date.mask(rows[AVAILABLE_FROM].gt(rows.available_date).fillna(False),
                                                              rows[AVAILABLE_FROM]))


def _vendor_evidence(access: FDataAccess, period: int, date: int) -> pd.DataFrame:
    """Give corroboration only raw witnesses that were eligible at the cutoff."""
    rows = access.get(period, access.SINGLE_TYPE)
    if AVAILABLE_FROM not in rows:
        return rows
    visible = ~rows[AVAILABLE_FROM].gt(date).fillna(False)
    visible &= ~rows[REPLACED_FROM].between(1, date).fillna(False)
    return rows.loc[visible]


def _select_pit_rows(rows: pd.DataFrame, val: str, date: int, table: str) -> pd.DataFrame:
    """Select the value available at the cutoff and record unresolved field conflicts."""
    rows, latest = _latest_filings(rows, date)
    ties = latest.loc[latest.duplicated(_PIT_KEYS, keep=False)]
    selected = latest.drop_duplicates(_PIT_KEYS).set_index(_PIT_KEYS)[[val]].sort_index()
    withdrawn = latest.loc[latest._flag.eq(99) & latest[val].isna(), _PIT_KEYS]
    blocked = set(withdrawn.itertuples(index=False, name=None))
    if not ties.empty:
        ties = ties.loc[ties.groupby(_PIT_KEYS, sort=False)[val].transform('nunique', dropna=False).gt(1)]
    if table == 'indicator' and not ties.empty:
        if 'ts_code' in ties and (val == 'fcfe' or _RECORDER.get() is not None):
            ties = ties.assign(_vendor_code=ties.ts_code)
        ties = indicator_candidates(ties.reset_index(drop=True))
        if (val != 'invest_capital' or _current_rules()) and (source := statement_for(val)):
            access = _STATEMENTS[source]
            for period, group in ties.groupby('end_date', sort=False):
                end = int(group.end_date.iloc[0])
                filing = _vendor_evidence(access, end, date)
                if access.supplements is not None and not filing.empty:
                    if 'end_date' not in filing:
                        filing = filing.assign(end_date=end)
                    filing = access.supplements.alias(filing, date)
                if val == 'roic':
                    group = _with_opening_capital(group, date, end)
                    if _current_rules():
                        group = _with_closing_capital(group, date, end, filing)
                balance = None
                if uses_period_end_shares(val):
                    balance_access = _STATEMENTS['balance']
                    balance = _vendor_evidence(balance_access, end, date)
                    if balance_access.supplements is not None and not balance.empty:
                        if 'end_date' not in balance:
                            balance = balance.assign(end_date=end)
                        balance = balance_access.supplements.alias(balance, date)
                values = corroborated_values(group, val, date, filing, balance=balance, extended=_current_rules())
                if not values.empty:
                    keys = pd.MultiIndex.from_product([values.index, [period]])
                    selected.loc[keys, val] = values.to_numpy()
                    ties = ties.loc[~(ties.end_date.eq(period) & ties.secid.isin(values.index))]

    evidence_cache: dict[tuple[str, int], pd.DataFrame] = {}

    def evidence_for(access: FDataAccess, end: int) -> pd.DataFrame:
        source = access.SINGLE_TYPE
        if (source, end) not in evidence_cache:
            evidence_cache[source, end] = _vendor_evidence(access, end, date)
        return evidence_cache[source, end]

    for key, group in ties.groupby(_PIT_KEYS, sort=False):
        secid, end_date = int(group.secid.iloc[0]), int(group.end_date.iloc[0])
        remaining = group
        earlier = group
        if 'comp_type' in group or ('ts_code' in group and group.ts_code.nunique(dropna=False) > 1):
            earlier = rows.loc[rows.secid.eq(secid) & rows.end_date.eq(end_date)]
            remaining = _resolve_pit_tie(group, earlier)
        if (table == 'income' and val in _INCOME_CHECKS
                and (end_date >= EARNINGS_START or (val in ('ebit', 'ebitda') and not _original_rules()))
                and 'report_type' in remaining and remaining[val].nunique(dropna=False) > 1):
            reference = INDI if val in ('core_rd_exp', 'rd_exp') else CF
            evidence = evidence_for(reference, end_date)
            indicator = income = None
            if _current_rules() and val in ('ebit', 'ebitda') and len(remaining) == 2:
                alias = 920000 <= secid < 930000 and 'ts_code' in remaining and remaining.ts_code.nunique() > 1
                if 20160331 <= end_date <= 20181231 and 'comp_type' in remaining and remaining.comp_type.astype(str).eq('1').all():
                    income = evidence_for(IS, end_date)
                    # A complete same-version expense breakdown needs no indicator lookup.
                    if 'secid' in evidence:
                        amounts = evidence.loc[evidence.secid.eq(secid)].reindex(columns=list(DEPRECIATION))
                        if amounts.isna().any().any():
                            indicator = evidence_for(INDI, end_date)
                if alias:
                    indicator = evidence_for(INDI, end_date)
            remaining = corroborate_income(remaining, val, evidence, frozen=_original_rules(),
                                           prior=not _current_rules(), indicator=indicator, income=income)
            if (_current_rules() and not _V2_INPUTS.get() and val in ('ebit', 'ebitda')
                    and len(group) == len(remaining) == 2 and remaining[val].nunique(dropna=False) > 1):
                remaining = reviewed_profit_row(remaining, val, date, earlier, evidence)
        if _current_rules() and (table, val) in STATEMENT_CHECKS and remaining[val].nunique(dropna=False) > 1:
            comparison = evidence_for(INDI, end_date) if table == 'income' else None
            remaining = corroborate_statement(remaining, val, evidence_for(_STATEMENTS[table], end_date),
                                              comparison, FDataAccess.supplements)
        if remaining[val].nunique(dropna=False) <= 1:
            selected.loc[key, val] = remaining[val].iloc[0]
        else:
            selected.loc[key, val] = np.nan
            blocked.add((secid, end_date))
            _blocked_candidates(table, val, secid, end_date, int(group.ann_date.iloc[0]), remaining, date)
    if not _LEGACY_HISTORY.get() and selected[val].isna().any() and len(rows) > len(selected):
        # A later blank superseding a disclosed number may itself be a withdrawal.
        # It is not an ordinary missing quarter.
        earlier = rows.loc[rows[val].notna() & rows.duplicated(_PIT_KEYS, keep=False), _PIT_KEYS]
        missing = selected.index[selected[val].isna()]
        blocked.update(missing.intersection(pd.MultiIndex.from_frame(earlier)).tolist())
    selected.attrs[_PIT_BLOCKED] = frozenset(blocked)
    return selected


def _pit_block_mask(df: pd.DataFrame, source: pd.DataFrame) -> pd.Series:
    blocked = source.attrs.get(_PIT_BLOCKED)
    return pd.Series(df.index.isin(blocked) if blocked else False, index=df.index)


class _BlockedKeys(frozenset):
    """Pandas copies attrs on every slice. These immutable tuple keys are safe to share."""

    def __deepcopy__(self, memo):
        return self


def _estimated_mask(df: pd.DataFrame) -> pd.Series:
    keys = df.attrs.get(_ESTIMATED)
    return pd.Series(df.index.isin(keys) if keys else False, index=df.index)


def financial_disclosure_blocked(history: pd.Series | pd.DataFrame) -> pd.Series:
    """Identify unresolved disclosures and their dependencies, excluding ordinary gaps."""
    return pd.Series(history.index.isin(history.attrs.get(_DISCLOSURE_BLOCKED, ())), index=history.index)


def _track_estimates(df: pd.DataFrame, estimates: pd.Series, source: pd.DataFrame, *,
                     estimate_current: pd.Series | None = None) -> pd.DataFrame:
    """Preserve provenance and require a real current filing at each issuer's tail."""
    df.attrs.pop(_ESTIMATED, None)
    if estimates.any():
        # The rolling grid can extend beyond an individual issuer's last filing.
        last_keys = source.index[~source.index.get_level_values('secid').duplicated(keep='last')]
        last = df.index.isin(last_keys)
        df = _apply_pit_mask(df, _pit_block_mask(df, df) | (
            last & (estimates if estimate_current is None else estimate_current)))
        valid = estimates & df.notna().any(axis=1)
        if valid.any():
            df.attrs[_ESTIMATED] = _BlockedKeys(df.index[valid].tolist())
    return df


def _apply_pit_mask(df: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    if mask.any():
        df = df.mask(mask)
        df.attrs[_PIT_BLOCKED] = _BlockedKeys(df.index[mask].tolist())
    else:
        df.attrs.pop(_PIT_BLOCKED, None)
    return df


def mask_unresolved_latest(value: pd.Series, history: pd.Series | pd.DataFrame) -> pd.Series:
    """Keep an unresolved trailing filing from becoming an older valid observation."""
    blocked = history.attrs.get(_PIT_BLOCKED)
    if not blocked:
        return value
    present = history.notna() if isinstance(history, pd.Series) else history.notna().any(axis=1)
    conflict = pd.Series(history.index.isin(blocked), index=history.index)
    latest = conflict[present | conflict].groupby(level='secid').last()
    return value.mask(latest.reindex(value.index, fill_value=False))


def _calc_diff(df : pd.DataFrame , shift : int = 1 , method : DiffMethod | None = 'pct'):
    method = method or 'pct'
    base = df.groupby('secid').shift(shift)
    diff = df - base
    if method == 'pct':
        diff = diff / base.abs().where(base.ne(0))
    return diff


def financial_change(history: pd.DataFrame, shift: int, method: DiffMethod | None = 'pct') -> pd.DataFrame:
    """Align reporting periods before lagging, preserving unresolved source observations."""
    if history.empty:
        return history.copy()
    periods = history.index.get_level_values('end_date')
    quarter_index = pd.MultiIndex.from_product([
        history.index.get_level_values('secid').unique(),
        CALENDAR.qe_within(int(periods.min()), int(periods.max())),
    ], names=_PIT_KEYS)
    aligned = history.reindex(quarter_index)
    blocked = _pit_block_mask(aligned, history)
    result = _calc_diff(aligned, shift, method)
    blocked = blocked | blocked.groupby(level='secid').shift(shift, fill_value=False)
    result = _apply_pit_mask(result, blocked)
    if history.attrs.get(_DISCLOSURE_BLOCKED):
        protected = financial_disclosure_blocked(aligned)
        protected |= protected.groupby(level='secid').shift(shift, fill_value=False)
        result.attrs[_DISCLOSURE_BLOCKED] = _BlockedKeys(result.index[protected])
    if history.attrs.get(_ESTIMATED):
        estimated = _estimated_mask(aligned)
        estimated |= estimated.groupby(level='secid').shift(shift, fill_value=False)
        result = _track_estimates(result, estimated, history)
    return result


@contextmanager
def _single_value_policy():
    """Keep original single-observation semantics even for transforms with long warm-ups."""
    token = _LEGACY_HISTORY.set(True)
    try:
        yield
    finally:
        _LEGACY_HISTORY.reset(token)


def _history_request(method):
    """Retain strict single-observation behavior outside cumulative research flows."""
    @wraps(method)
    def query(self, data_type, val, date, lastn=1, pivot=False, ffill=False, qtr_method=None, *args, **kwargs):
        derived = method.__name__ in ('_get_data_qtr_hist', '_get_data_ttm_hist')
        estimate = derived and _estimate_basis(data_type, val, self._get_qtr_method(qtr_method))
        with _single_value_policy() if lastn == 1 and not estimate else nullcontext():
            return method(self, data_type, val, date, lastn, pivot, ffill, qtr_method, *args, **kwargs)
    return query


def _latest_request(method):
    """Use the same cumulative basis in latest and history research queries."""
    @wraps(method)
    def query(self, data_type, val, date, qtr_method=None):
        estimate = _estimate_basis(data_type, val, self._get_qtr_method(qtr_method))
        with nullcontext() if estimate else _single_value_policy():
            return method(self, data_type, val, date, qtr_method)
    return query


class FDataAccess(DateDataAccess):
    """
    Abstract base for point-in-time financial statement data access.

    Subclasses set ``SINGLE_TYPE`` to one of the ``DB_KEYS`` entries and
    optionally override ``FROZEN_QTR_METHOD``, ``DEFAULT_*_METHOD``, and
    ``ANN_DATA_COL``.

    Key transformations
    -------------------
    ``acc``   : Cumulative (YTD) values — raw from the database.
    ``qtr``   : Single-quarter values via differencing (``'diff'``) or exact reporting.
    ``ttm``   : Trailing-twelve-months sum / mean over 4 consecutive quarters.
    ``qoq``   : Quarter-on-quarter growth rate.
    ``yoy``   : Year-on-year growth rate.

    All ``*_hist`` methods return a MultiIndex ``(secid, end_date)`` DataFrame
    with the ``lastn`` most recent observations.
    All ``*_latest`` methods return a per-secid ``pd.Series``.
    """
    MAX_LEN = 40
    DATE_KEY = 'end_date'
    DB_SRC = 'financial'
    DB_KEYS = {
        'income' : 'income' ,
        'cashflow' : 'cashflow' ,
        'balance' : 'balance' ,
        'dividend' : 'dividend' ,
        'disclosure' : 'disclosure' ,
        'express' : 'express' ,
        'forecast' : 'forecast' ,
        'mainbz' : 'mainbz' ,
        'indicator' : 'indicator'
    }
    ANN_DATA_COL : str = 'ann_date'
    SINGLE_TYPE : str | Any = None
    FROZEN_QTR_METHOD  : QtrMethod | None = None
    DEFAULT_QTR_METHOD : QtrMethod = 'diff'
    DEFAULT_QOQ_METHOD : QoQMethod = 'qtr'
    DEFAULT_YOY_METHOD : YoyMethod = 'ttm'
    @class_property
    def supplements() -> FinancialSupplements | None:
        return _reviewed_filings(not (_V2_INPUTS.get() or _FROZEN_REPLAY.get()),
                                 include_revisions=_LEGACY_PARTITIONS.get() is None)

    def _pandas_collection(self, data_type: str) -> DFCollection:
        partitions = _LEGACY_PARTITIONS.get()
        if partitions is None:
            return super()._pandas_collection(data_type)
        key = type(self), data_type
        if key not in partitions:
            partitions[key] = DFCollection(self.MAX_LEN, self.DATE_KEY)
        return partitions[key]

    def data_loader(self , date , data_type):
        """Load a single-date slice for ``data_type`` without NA column checking."""
        table = self.DB_KEYS[data_type]
        use_current = not _V2_INPUTS.get()
        current_revisions = use_current and _LEGACY_PARTITIONS.get() is None
        excluded = vendor_exclusions().get((table, date), {}) if use_current else {}
        floors = vendor_availability_floors().get((table, date), {}) if current_revisions else {}
        if use_current and (table == 'indicator' or excluded or floors):
            raw = DB.load(self.DB_SRC, table, date, check_na_cols=False, vendor_history=True)
            kept = exclude_vendor_versions(raw, table, date)
            kept, matched = apply_vendor_availability_floors(kept, table, date) if floors else (kept, set())
            if AVAILABLE_FROM in kept and (table == 'indicator' or excluded or matched):
                timed = pd.Series(table == 'indicator', index=kept.index)
                if excluded:
                    timed |= kept.secid.isin(code for code, _ in excluded)
                for code, vendor_day in matched:
                    timed |= kept.secid.eq(code) & pd.to_numeric(kept[self.ANN_DATA_COL], errors='coerce').eq(vendor_day)
                dated = kept.loc[timed & ~kept[LEGACY_ROW].eq(False)].drop(
                    columns=[name for name in VERSION_COLUMNS if name not in (AVAILABLE_FROM, REPLACED_FROM)])
                ordinary = legacy_rows(kept.loc[~timed])
                frame = pd.concat([ordinary, dated], ignore_index=True) if not ordinary.empty else dated
            else:
                frame = legacy_rows(kept)
        else:
            frame = DB.load(self.DB_SRC, table, date, check_na_cols=False)
        supplements = self.supplements
        return frame if supplements is None else supplements.append(table, date, frame)

    def get_ann_dt(self, date, latest_n=1, within_days=365):
        """Return first disclosures, using formal successors of comparison reports in latest-event reads."""
        assert self.SINGLE_TYPE, 'SINGLE_TYPE must be set'
        quarters = tuple(map(int, CALENDAR.qe_trailing(date, latest_n + 5, 0)))
        policy = _reviewed_pit()
        raw = (self.gets(list(quarters), self.SINGLE_TYPE, rename_date_key='end_date')
               if policy is None else pd.DataFrame())
        if policy is not None:
            frames = [policy.announcement_events(self.SINGLE_TYPE, period, date, latest=latest_n > 0)
                      for period in quarters]
            events = pd.concat(frames, ignore_index=True)
        elif raw.empty:
            events = pd.DataFrame(columns=[*_PIT_KEYS, 'published_date', 'available_date'])
        else:
            stamps = _vendor_availability(canonical_dates(raw, self.ANN_DATA_COL, periods=raw.index.to_series()))
            events = stamps[['secid', 'published_date', 'available_date']].reset_index()
        if policy is None and self.supplements is not None and self.supplements.recovered is not None:
            recovered = self.supplements.recovered.filings(self.SINGLE_TYPE, quarters)
            if not recovered.empty:
                extra = recovered.rename(columns={'ann_date': 'available_date', 'published': 'published_date'})
                events = pd.concat([events, extra[events.columns]], ignore_index=True)
        if policy is None and self.supplements is not None:
            dates = self.supplements.publication_events(self.SINGLE_TYPE, quarters)
            if not dates.empty:
                # Field corrections can identify the publication day of an existing event.
                # A single corrected field does not establish a new whole-report event.
                identity = [*_PIT_KEYS, 'available_date']
                dates = dates.drop_duplicates(identity, keep=False)
                dates = dates.rename(columns={'published_date': '_verified_date'})
                events = events.merge(dates, on=identity, how='left', validate='m:1')
                events['published_date'] = events['_verified_date'].combine_first(events.published_date)
                events = events.drop(columns='_verified_date')
        events = events.dropna(subset=['available_date', 'end_date'])
        events = events.loc[events.secid.ge(0) & events.available_date.le(date)]
        events = events.astype({'end_date': int, 'available_date': int, 'published_date': 'Int64'})
        events = events.sort_values(['available_date', 'published_date']).drop_duplicates(_PIT_KEYS)
        if self.supplements is not None:
            events = self.supplements.alias(events, date).drop_duplicates(_PIT_KEYS)
        # Legacy callers receive the former usable-day alias. Event studies can
        # use published_date explicitly after selecting the corresponding value.
        events = events.assign(ann_date=events.available_date)
        events['td_backward'] = CALENDAR.tds(events['available_date'], backward=True)
        events['td_forward'] = CALENDAR.tds(events['available_date'], backward=False)
        events = events.loc[events.td_forward.le(date)]
        if within_days > 0:
            events = events.loc[events.td_backward.ge(CALENDAR.cd(date, -within_days))]
        events = events.sort_values(['secid', 'td_backward', 'end_date']).set_index(_PIT_KEYS)
        if latest_n <= 0:
            return events
        group = events.reset_index().groupby('secid')
        events = group.tail(1) if latest_n == 1 else group.tail(latest_n).drop_duplicates('secid')
        return events.set_index(_PIT_KEYS)

    def get_ann_calendar(self , date , after_days = 7 , within_days = 365):
        """
        Build a boolean mask indicating which (secid, date) pairs had an announcement
        in the ``after_days`` days following the given date.

        Returns a DataFrame indexed by ``(secid, date)`` with a single bool column
        ``anndt``, useful for building event-study style datasets.
        """
        assert after_days > 0 , f'after_days must be greater than 0 , got {after_days}'
        dates = CALENDAR.trailing(date , within_days , 'cd')
        ann_dt = self.get_ann_dt(date , 0 , within_days).reset_index('end_date' , drop=True).assign(count = 1)
        v = ann_dt.pivot_table(index='available_date', columns='secid', values='count').reindex(dates).fillna(0)

        ann_calendar = pd.DataFrame(0, index=v.index, columns=v.columns)
        for i in range(after_days):
            ann_calendar += v.shift(i).fillna(0)
        ann_calendar = ann_calendar.melt(ignore_index=False).reset_index().rename(columns={'available_date': 'date', 'value': 'anndt'})
        return ann_calendar[ann_calendar['anndt'] > 0].set_index(['secid','date']).sort_index().astype(bool)

    @staticmethod
    def index_interpolate(df : pd.DataFrame , year_only : bool = False, *, include_blank: bool = False):
        """
        Fill in missing quarter-end dates in a ``(secid, end_date)`` MultiIndex DataFrame.

        Expands each secid's date range from its min to max quarter-end to a
        full Cartesian grid of quarter-ends (or year-ends when ``year_only=True``),
        then reindexes to introduce NaN for any missing quarters.
        """
        observed = df.index if include_blank else df.index[df.notna().any(axis=1) | _pit_block_mask(df, df)]
        old_index = observed.to_frame(index=False)
        if old_index.empty:
            return df.iloc[:0]
        min_end_date : pd.Series | Any = old_index.groupby('secid')['end_date'].min()
        max_end_date : pd.Series | Any = old_index.groupby('secid')['end_date'].max()
        index_range = min_end_date.rename('min').to_frame().join(max_end_date.rename('max'))
        full_index = pd.MultiIndex.from_product([old_index['secid'].unique().tolist() , 
                                                 CALENDAR.qe_within(index_range['min'].min(), index_range['max'].max(), year_only = year_only).tolist()],
                                                 names = ['secid' , 'end_date'])
        new_index = full_index.to_frame(index=False).join(index_range , on = ['secid'] , how='left')
        new_index = new_index[(new_index['end_date'] >= new_index['min']) & (new_index['end_date'] <= new_index['max'])].set_index(['secid' , 'end_date'])
        return df.reindex(new_index.index)

    @staticmethod
    def value_interpolate(df: pd.DataFrame, method: QtrMethod, year_only: bool = False):
        """Estimate isolated interior gaps on a regular, PIT-selected, single-field grid.

        Read both anchors from the original panel. Cumulative flows reset at January:
        split the first half evenly for a missing Q1, or estimate a missing Q4 flow
        from the adjacent single-quarter flows before adding it to the nine-month YTD.
        """
        if df.empty:
            return df
        if len(df.columns) != 1:
            raise ValueError('Expected a single financial field')
        values = df.iloc[:, 0].to_numpy(dtype=float, na_value=np.nan)
        missing = np.flatnonzero(np.isnan(values))
        if not len(missing):
            return df
        stocks = df.index.get_level_values('secid').to_numpy()
        blocked = _pit_block_mask(df, df).to_numpy(dtype=bool)
        valid = np.isfinite(values) & ~blocked
        gap = missing[(missing > 0) & (missing < len(df) - 1)]
        gap = gap[~blocked[gap] & valid[gap - 1] & valid[gap + 1]
                  & (stocks[gap - 1] == stocks[gap]) & (stocks[gap] == stocks[gap + 1])]
        if not len(gap):
            return df
        estimates = (values[gap - 1] + values[gap + 1]) / 2
        if method == 'diff' and not year_only:
            ends = df.index.get_level_values('end_date').to_numpy(dtype=int)[gap] % 10000
            estimates[ends == 331] = values[gap[ends == 331] + 1] / 2
            annual = gap[ends == 1231]
            estimates[ends == 1231] = np.nan
            usable = (annual >= 2) & valid[annual - 2] & (stocks[annual - 2] == stocks[annual])
            q4 = annual[usable]
            estimates[np.flatnonzero(ends == 1231)[usable]] = (
                values[q4 - 1] + (values[q4 - 1] - values[q4 - 2] + values[q4 + 1]) / 2)
        keep = np.isfinite(estimates)
        filled = values.copy()
        filled[gap[keep]] = estimates[keep]
        result = pd.DataFrame(filled, index=df.index, columns=df.columns)
        result.attrs.update(df.attrs)
        result.attrs[_ESTIMATED] = _BlockedKeys(df.index[gap[keep]].tolist())
        return result

    @staticmethod
    def _interpolate_flow_basis(df: pd.DataFrame) -> pd.DataFrame:
        """Allocate reported YTD differences inside a fiscal year using PIT anchors."""
        isolated = FDataAccess.value_interpolate(df, 'diff')
        if isolated.empty or isolated.iloc[:, 0].notna().all():
            return isolated
        periods = df.index.get_level_values('end_date').to_numpy(dtype=int)
        issuers = df.index.get_level_values('secid')
        groups, years = pd.factorize(pd.MultiIndex.from_arrays([issuers, periods // 10000]))
        quarter = periods % 10000 // 300 - 1
        actual = np.full((len(years), 4), np.nan)
        values = df.iloc[:, 0].to_numpy(dtype=float, na_value=np.nan)
        actual[groups, quarter] = values
        slots = np.zeros_like(actual, dtype=bool)
        slots[groups, quarter] = ~_pit_block_mask(df, df).to_numpy(dtype=bool)
        missing = slots & np.isnan(actual)
        filled = actual.copy()
        for right in range(1, 4):
            open_gap = np.isfinite(actual[:, right])
            for left in range(right - 2, -2, -1):
                open_gap &= missing[:, left + 1]
                if right == 3 and left == -1:
                    # An annual total alone does not establish interim history.
                    continue
                start = actual[:, left] if left >= 0 else np.zeros(len(years))
                usable = open_gap & np.isfinite(start)
                weight = np.arange(1, right - left) / (right - left)
                filled[usable, left + 1:right] = (
                    start[usable, None] * (1 - weight) + actual[usable, right, None] * weight
                )
        # Preserve the isolated annual estimate and the original finite values.
        result_values = isolated.iloc[:, 0].to_numpy(dtype=float, copy=True)
        use = np.isnan(result_values)
        result_values[use] = filled[groups[use], quarter[use]]
        result = pd.DataFrame(result_values, index=df.index, columns=df.columns)
        result.attrs.update(isolated.attrs)
        estimated = np.isnan(values) & np.isfinite(result_values)
        if estimated.any():
            result.attrs[_ESTIMATED] = _BlockedKeys(df.index[estimated])
        return result

    def _fin_hist_data_transform(self , df : pd.DataFrame , val : str , benchmark_df : pd.DataFrame | None = None ,
                                 lastn = 1 , pivot = False , ffill = False):
        """
        Post-process a historical financial DataFrame: align to benchmark, ffill, tail, pivot.

        Aligns to ``benchmark_df`` if provided (masks positions where benchmark is NaN),
        optionally forward-fills within each secid, keeps only the last ``lastn`` rows,
        replaces inf values with NaN, and optionally pivots to wide format.
        """
        blocked = _pit_block_mask(df, df)
        disclosure_blocked = df.attrs.get(_DISCLOSURE_BLOCKED)
        if benchmark_df is not None:
            df = df.reindex(benchmark_df.index).where(~benchmark_df.isna() , np.nan)
            blocked = blocked.reindex(df.index, fill_value=False) | _pit_block_mask(df, benchmark_df)
        if ffill:
            estimates = df.attrs.get(_ESTIMATED)
            sections = blocked.groupby(level='secid').cumsum()
            df = df.groupby(['secid', sections]).ffill()
            if estimates:
                df.attrs[_ESTIMATED] = estimates
        df = _apply_pit_mask(df, blocked)
        df = df.groupby('secid').tail(lastn).replace([np.inf , -np.inf] , np.nan)
        if df.attrs.get(_ESTIMATED):
            df.attrs[_ESTIMATED] = _BlockedKeys(df.index[_estimated_mask(df)].tolist())
        if disclosure_blocked:
            df.attrs[_DISCLOSURE_BLOCKED] = _BlockedKeys(df.index[df.index.isin(disclosure_blocked)])
        if pivot:
            df = df.pivot_table(val , 'end_date' , 'secid').sort_index()
        return df
    
    def _get_qtr_method(self , qtr_method : QtrMethod | None = None):
        """Resolve the quarter method: use FROZEN_QTR_METHOD if set, else fall back to arg or DEFAULT."""
        if self.FROZEN_QTR_METHOD: 
            qtr_method = self.FROZEN_QTR_METHOD
        elif qtr_method is None: 
            qtr_method = self.DEFAULT_QTR_METHOD
        return qtr_method

    @_history_request
    def _get_data_acc_hist(self , data_type : str , val : str , date : int , lastn = 1 ,
                           pivot = False , ffill = False , qtr_method : QtrMethod | None = None ,
                           year_only = False, *, output_starts: dict[int, int] | None = None,
                           estimate_basis: bool = False):
        """
        Load historical cumulative (YTD) values for ``val`` from ``data_type``.

        Selects the latest visible disclosure per ``(secid, end_date)`` and
        resolves same-day versions, then aligns quarter-end slots.
        Estimate isolated historical gaps only. Explicit withdrawals remain unavailable.
        Returns a MultiIndex ``(secid, end_date)`` DataFrame with the ``lastn`` tails.
        """
        assert data_type in ['income' , 'cashflow' , 'balance' , 'indicator'] , \
            f'invalid data_type: {data_type} , must be one of ' + str(['income' , 'cashflow' , 'balance' , 'indicator'])
        qtr_method = self._get_qtr_method(qtr_method)

        # An issuer may lag the calendar by more than four quarters. Every
        # observable output slot needs its own prior YTD, plus up to two
        # earlier anchors for the isolated Q4 estimate.
        extra = 6 if output_starts is not None else 0
        dates = CALENDAR.qe_trailing(date, n_past=lastn + 4 + extra, year_only=year_only)

        def align(frame: pd.DataFrame, include_blank: bool) -> pd.DataFrame:
            if output_starts is not None and not frame.empty:
                # Keep the original issuer set and start dates even when
                # earlier reports are separated by a long gap.
                index = frame.index
                first = dates[max(0, len(dates) - lastn - 4)]
                visible = index[index.get_level_values('end_date') >= first]
                starts = visible.to_frame(index=False).groupby('secid').end_date.min()
                output_starts.update(zip(starts.index.to_numpy(), starts.to_numpy()))
            if estimate_basis and not frame.empty:
                first = frame.groupby(level='secid').head(1).index
                starts_of_year = pd.MultiIndex.from_arrays(
                    [first.get_level_values('secid'), first.get_level_values('end_date') // 10000 * 10000 + 331],
                    names=_PIT_KEYS,
                )
                starts_of_year = starts_of_year[starts_of_year.get_level_values('end_date') >= dates[0]]
                frame = frame.reindex(frame.index.union(starts_of_year))
            return self.index_interpolate(frame, year_only=year_only, include_blank=include_blank)
        cache = _observation_cache.get()
        prepare = cache[2] if cache is not None else _prepare_filings
        if ((data_type == 'cashflow' and val in _FREE_CASH_FIELDS)
                or (data_type == 'income' and val in _COMPUTED_EARNINGS)):
            periods = tuple(map(int, dates))
            if data_type == 'income':
                df_acc = _computed_earnings_at(date, periods, val)
            else:
                compute = cache[3] if cache is not None else _free_cash_flow_at
                df_acc = compute(date, periods)[[val]].copy()
            df_acc = _apply_pit_mask(df_acc, df_acc[val].isna())
            df_acc = align(df_acc, True)
            df_acc = _apply_pit_mask(df_acc, df_acc[val].isna())
            return self._fin_hist_data_transform(df_acc, val, None, lastn, pivot, ffill)
        policy = _reviewed_pit()
        if policy is not None:
            raw = pd.DataFrame()
            frames = [_whole_values(policy, data_type, int(period), date, (val,)) for period in dates]
            df_acc = pd.concat(frames)[[val]] if frames else pd.DataFrame(columns=[val])
            blocked = frozenset().union(*(frame.attrs.get(_PIT_BLOCKED, ()) for frame in frames))
            df_acc.attrs[_PIT_BLOCKED] = blocked
        else:
            raw = prepare(self, tuple(map(int, dates)), data_type, val)
            if raw.empty and not (estimate_basis and raw.attrs.get(_EXCLUDED_DATES)):
                index = pd.MultiIndex.from_arrays([[], []], names=_PIT_KEYS)
                return self._fin_hist_data_transform(pd.DataFrame({val: pd.Series(dtype=float)}, index=index),
                                                     val, lastn=lastn, pivot=pivot, ffill=ffill)
            df_acc = _select_pit_rows(raw, val, date, data_type)
        include_blank = qtr_method == 'diff' or val == 'inventories'
        # Do not turn an explicitly quarantined vendor version into a normal gap.
        # A valid original or later correction still takes precedence.
        if not _LEGACY_HISTORY.get() and raw.attrs.get(_EXCLUDED_DATES):
            excluded = pd.DataFrame(raw.attrs[_EXCLUDED_DATES], columns=[*_PIT_KEYS, 'ann_date'])
            excluded = excluded.loc[excluded.ann_date.le(date)]
            if self.supplements is not None:
                excluded = self.supplements.alias(excluded, date)
            if estimate_basis:
                excluded_index = pd.MultiIndex.from_frame(excluded[_PIT_KEYS]).unique()
                df_acc = df_acc.reindex(df_acc.index.union(excluded_index))
            else:
                df_acc = align(df_acc, include_blank)
            absent = df_acc.index.isin(pd.MultiIndex.from_frame(excluded[_PIT_KEYS])) & df_acc[val].isna()
            df_acc = _apply_pit_mask(df_acc, _pit_block_mask(df_acc, df_acc) | absent)
            if estimate_basis:
                df_acc = align(df_acc, include_blank)
        else:
            df_acc = align(df_acc, include_blank)
        if _LEGACY_HISTORY.get() and not include_blank:
            # In-flight legacy replay forward-filled exact levels only for conflict-free issuers.
            blocked = _pit_block_mask(df_acc, df_acc)
            unaffected = ~blocked.groupby(level='secid').transform('any')
            clean = df_acc.loc[unaffected].groupby('secid').ffill()
            df_acc.loc[unaffected, val] = clean[val].to_numpy()
            df_acc = _apply_pit_mask(df_acc, blocked)
        else:
            # EBITDA has a semiannual cadence. Do not create Q1/Q3 observations.
            if not _LEGACY_HISTORY.get() and df_acc.attrs.get(_PIT_BLOCKED):
                df_acc.attrs[_DISCLOSURE_BLOCKED] = _BlockedKeys(df_acc.attrs[_PIT_BLOCKED])
            if estimate_basis:
                df_acc = self._interpolate_flow_basis(df_acc)
            elif not _LEGACY_HISTORY.get() and lastn > 1 and val not in _NO_FINANCIAL_INTERPOLATION:
                method = 'exact' if data_type == 'indicator' and val not in _YTD_INDICATORS else qtr_method
                df_acc = self.value_interpolate(df_acc, method, year_only=year_only)
            df_acc = _apply_pit_mask(df_acc, df_acc[val].isna())
        return self._fin_hist_data_transform(df_acc, val, None, lastn, pivot, ffill)

    @_history_request
    def _get_data_qtr_hist(self , data_type : str , val : str , date : int , lastn = 1 ,
                           pivot = False , ffill = False , qtr_method : QtrMethod | None = None):
        """
        Compute single-quarter values by differencing consecutive cumulative quarters.

        For ``qtr_method='diff'``: subtracts each quarter-start (year-start stub at 0)
        from the cumulative to obtain single-quarter values.
        For ``qtr_method='exact'``: returns the raw accumulated values unchanged
        (delegates to ``_get_data_acc_hist``).
        Aligned to the cumulative index via ``_fin_hist_data_transform``.
        """
        qtr_method = self._get_qtr_method(qtr_method)
        if qtr_method == 'exact':
            return self._get_data_acc_hist(data_type, val, date, lastn, pivot, ffill,
                                           qtr_method=None if _LEGACY_HISTORY.get() else qtr_method)

        estimate = not _LEGACY_HISTORY.get() and _estimate_basis(data_type, val, qtr_method)
        starts: dict[int, int] | None = {} if estimate else None
        depth = max(3, lastn) if estimate else lastn
        df_acc = self._get_data_acc_hist(data_type, val, date, depth + 4, qtr_method=qtr_method,
                                        output_starts=starts, estimate_basis=estimate)
        end = df_acc.index.get_level_values('end_date')
        previous = df_acc.groupby('secid').shift()
        previous.loc[end % 10000 == 331] = 0.
        df_qtr = df_acc - previous
        df_qtr = _apply_pit_mask(df_qtr, df_qtr[val].isna())
        if df_acc.attrs.get(_ESTIMATED):
            estimated = _estimated_mask(df_acc)
            prior = estimated.groupby(level='secid').shift(fill_value=False)
            df_qtr = _track_estimates(df_qtr, estimated | (prior & (end % 10000 != 331)), df_acc,
                                       estimate_current=estimated if estimate else None)
        if df_acc.attrs.get(_DISCLOSURE_BLOCKED):
            blocked = financial_disclosure_blocked(df_acc)
            prior_blocked = blocked.groupby(level='secid').shift(fill_value=False)
            protected = blocked | ((end % 10000 != 331) & prior_blocked)
            df_qtr.attrs[_DISCLOSURE_BLOCKED] = _BlockedKeys(df_acc.index[protected])
        if starts is not None:
            first = pd.Series(starts, dtype=float).reindex(df_acc.index.get_level_values('secid')).to_numpy()
            df_acc = df_acc.loc[end >= first]
            df_qtr = df_qtr.reindex(df_acc.index)
        return self._fin_hist_data_transform(df_qtr, val, df_acc, lastn, pivot, ffill)

    @_history_request
    def _get_data_ttm_hist(self , data_type : str , val : str , date : int , lastn = 1 ,
                           pivot = False , ffill = False , qtr_method : QtrMethod | None = None):
        """
        Compute trailing-twelve-months values.

        For cumulative flows: YTD plus prior annual less prior YTD, or the annual itself.
        For ``qtr_method='exact'``: rolling 5-quarter mean.
        Handles a pandas groupby-rolling multi-index duplication bug by
        resetting the extra level when present.
        """
        qtr_method = self._get_qtr_method(qtr_method)
        if qtr_method == 'diff' and (data_type in ('income', 'cashflow')
                                     or val in ('fcfe', 'gross_margin', 'profit_dedt', 'ocfps')):
            # EBITDA is reported on a semiannual cadence in the income endpoint.
            semiannual = data_type == 'income' and val in ('ebitda', 'computed_ebitda')
            estimate = not _LEGACY_HISTORY.get() and _estimate_basis(data_type, val, qtr_method)
            starts: dict[int, int] | None = None if _LEGACY_HISTORY.get() else {}
            depth = max(3, lastn) if estimate else lastn
            acc = self._get_data_acc_hist(data_type, val, date, (2 if semiannual else 1) * depth + 4,
                                          qtr_method='diff', output_starts=starts, estimate_basis=estimate)
            if semiannual:
                acc = acc.loc[(acc.index.get_level_values('end_date') % 10000).isin([630, 1231])]
            if acc.empty:
                return self._fin_hist_data_transform(acc, val, lastn=lastn, pivot=pivot, ffill=ffill)
            periods = acc.index.get_level_values('end_date')
            stocks = acc.index.get_level_values('secid')
            prior_year = periods // 10000 - 1
            annual = pd.MultiIndex.from_arrays([stocks, prior_year * 10000 + 1231])
            comparable = pd.MultiIndex.from_arrays([stocks, periods - 10000])
            ttm = acc.copy()
            interim = periods % 10000 != 1231
            ttm.loc[interim, val] = (acc.loc[interim, val].to_numpy()
                                      + acc[val].reindex(annual[interim]).to_numpy()
                                      - acc[val].reindex(comparable[interim]).to_numpy())
            ttm = _apply_pit_mask(ttm, ttm[val].isna())
            if acc.attrs.get(_ESTIMATED):
                estimated = _estimated_mask(acc)
                dependencies = estimated.reindex(annual, fill_value=False).to_numpy() | (
                    estimated.reindex(comparable, fill_value=False).to_numpy())
                ttm = _track_estimates(ttm, estimated | (interim & dependencies), acc,
                                       estimate_current=estimated if estimate else None)
            if acc.attrs.get(_DISCLOSURE_BLOCKED):
                disputed: frozenset[tuple[int, int]] = acc.attrs[_DISCLOSURE_BLOCKED]
                protected = (acc.index.isin(disputed) | (interim & (annual.isin(disputed) | comparable.isin(disputed))))
                ttm.attrs[_DISCLOSURE_BLOCKED] = _BlockedKeys(acc.index[protected])
            if starts is not None:
                lower = pd.Series(starts, dtype=float).reindex(stocks).to_numpy()
                acc = acc.loc[periods >= lower]
                ttm = ttm.reindex(acc.index)
            return self._fin_hist_data_transform(ttm, val, acc, lastn, pivot, ffill)
        df_qtr = self._get_data_qtr_hist(data_type , val , date , lastn + 8 , pivot = False , ffill = False , qtr_method = qtr_method)
        quarters = df_qtr.index.get_level_values('end_date').unique().sort_values()
        if quarters.empty:
            return self._fin_hist_data_transform(df_qtr, val, lastn=lastn, pivot=pivot, ffill=ffill)
        full_index = pd.MultiIndex.from_product([df_qtr.index.get_level_values('secid').unique(), quarters])
        df_ttm = df_qtr.reindex(full_index)
        size = 4 if qtr_method == 'diff' else 5
        window = df_ttm.rolling(_QuarterWindow(len(quarters), size), min_periods=size)
        df_ttm = window.sum() if qtr_method == 'diff' else window.mean()
        assert isinstance(df_ttm , pd.DataFrame) , f'df_ttm must be a DataFrame , got {type(df_ttm)}'
        if df_qtr.attrs.get(_PIT_BLOCKED):
            mask = _pit_block_mask(df_ttm, df_qtr)
            blocked = mask.rolling(_QuarterWindow(len(quarters), size), min_periods=1).max().astype(bool)
            df_ttm = _apply_pit_mask(df_ttm, blocked)
        if df_qtr.attrs.get(_ESTIMATED):
            estimated = _estimated_mask(df_qtr).reindex(full_index, fill_value=False)
            window_estimates = estimated.rolling(_QuarterWindow(len(quarters), size), min_periods=1).max()
            df_ttm = _track_estimates(df_ttm, window_estimates.astype(bool), df_qtr)
        return self._fin_hist_data_transform(df_ttm , val , df_qtr , lastn , pivot , ffill)
    
    @_history_request
    def _get_data_qoq_hist(self , data_type : str , val : str , date : int , lastn = 1 ,
                           pivot = False , ffill = False ,
                           qtr_method : QtrMethod | None = None ,
                           qoq_method : QoQMethod | None = None , 
                           diff_method : DiffMethod | None = None):
        """
        Compute quarter-on-quarter growth rate: ``(current - prev) / abs(prev)``.

        The base series is determined by ``qoq_method`` (qtr, ttm, or acc).
        The previous quarter is obtained via a 1-quarter lag within each secid.
        """
        if qoq_method is None: 
            qoq_method = self.DEFAULT_QOQ_METHOD
        if qoq_method == 'acc' and self.SINGLE_TYPE != 'balance':
            raise ValueError(f'qoq_method={qoq_method} is not supported for {self.SINGLE_TYPE}')
        if qoq_method == 'qtr':
            df_qtr = self._get_data_qtr_hist(data_type , val , date , lastn + 2 , pivot = False , 
                                             ffill = False , qtr_method = qtr_method)
        elif qoq_method == 'ttm':
            df_qtr = self._get_data_ttm_hist(data_type , val , date , lastn + 2 , pivot = False , 
                                             ffill = False , qtr_method = qtr_method)
        else:
            df_qtr = self._get_data_acc_hist(data_type, val, date, lastn + 2, qtr_method=qtr_method)
        df_qoq = financial_change(df_qtr, 1, diff_method)
        return self._fin_hist_data_transform(df_qoq , val , df_qtr , lastn , pivot , ffill)
    
    @_history_request
    def _get_data_yoy_hist(self , data_type : str , val : str , date : int , lastn = 1 ,
                           pivot = False , ffill = False ,
                           qtr_method : QtrMethod | None = None ,
                           yoy_method : YoyMethod | None = None ,
                           diff_method : DiffMethod | None = None):
        """
        Compute year-on-year growth rate: ``(current - prev_year) / abs(prev_year)``.

        The base series is determined by ``yoy_method`` (ttm, acc, or qtr).
        The same-quarter prior year is obtained via a 4-quarter lag within each secid.
        """
        if yoy_method is None: 
            yoy_method = self.DEFAULT_YOY_METHOD
        if yoy_method == 'ttm':
            df_qtr = self._get_data_ttm_hist(data_type , val , date , lastn + 5 , pivot = False , 
                                             ffill = False , qtr_method = qtr_method)
        elif yoy_method == 'acc':
            df_qtr = self._get_data_acc_hist(data_type , val , date , lastn + 5 , pivot = False , 
                                             ffill = False)
        elif yoy_method == 'qtr':
            df_qtr = self._get_data_qtr_hist(data_type , val , date , lastn + 5 , pivot = False , 
                                             ffill = False , qtr_method = qtr_method)
        df_yoy = financial_change(df_qtr, 4, diff_method)
        return self._fin_hist_data_transform(df_yoy , val , df_qtr , lastn , pivot , ffill)
    
    def _fin_latest_data_transform(self , df : pd.DataFrame , val : str):
        """Extract the last non-NaN value per secid from a ``(secid, end_date)`` DataFrame."""
        visible = df.notna().any(axis=1) | _pit_block_mask(df, df)
        latest = df.loc[visible].groupby('secid').tail(1)[val]
        result = latest.droplevel('end_date')
        if _TRACE_LATEST_PERIODS.get():
            result.attrs[_LATEST_PERIODS] = _BlockedKeys(latest.index)
        if result.attrs.get(_ESTIMATED):
            estimated = latest.index.isin(result.attrs[_ESTIMATED])
            result.attrs[_ESTIMATED] = _BlockedKeys(result.index[estimated])
        return result

    @_single_value_policy()
    def _get_data_acc_latest(self , data_type : str , val : str , date : int):
        """Return the latest cumulative value per secid as of ``date``."""
        df_acc = self._get_data_acc_hist(data_type , val , date , 3)
        return self._fin_latest_data_transform(df_acc , val)

    @_latest_request
    def _get_data_qtr_latest(self , data_type : str , val : str , date : int ,
                             qtr_method : QtrMethod | None = None):
        """Return the latest single-quarter value per secid as of ``date``."""
        df_qtr = self._get_data_qtr_hist(data_type , val , date , 3 , ffill = False , qtr_method = qtr_method)
        return self._fin_latest_data_transform(df_qtr , val)

    @_latest_request
    def _get_data_ttm_latest(self , data_type : str , val : str , date : int ,
                             qtr_method : QtrMethod | None = None):
        """Return the latest TTM value per secid as of ``date``."""
        df_ttm = self._get_data_ttm_hist(data_type , val , date , 3 , ffill = False , qtr_method = qtr_method)
        return self._fin_latest_data_transform(df_ttm , val)

    @_single_value_policy()
    def _get_data_qoq_latest(self , data_type : str , val : str , date : int ,
                             qtr_method : QtrMethod | None = None ,
                             qoq_method : QoQMethod | None = None):
        """Return the latest QoQ growth rate per secid as of ``date``."""
        df_qoq = self._get_data_qoq_hist(data_type , val , date , 3 ,
                                         qtr_method = qtr_method , qoq_method = qoq_method)
        return self._fin_latest_data_transform(df_qoq , val)

    @_single_value_policy()
    def _get_data_yoy_latest(self , data_type : str , val : str , date : int ,
                             qtr_method : QtrMethod | None = None ,
                             yoy_method : YoyMethod | None = None):
        """Return the latest YoY growth rate per secid as of ``date``."""
        df_yoy = self._get_data_yoy_hist(data_type , val , date , 3 , qtr_method = qtr_method , yoy_method = yoy_method)
        return self._fin_latest_data_transform(df_yoy , val)
    
    @property
    def fields(self):
        """Return the column names available in ``SINGLE_TYPE``."""
        assert self.SINGLE_TYPE is not None , 'SINGLE_TYPE must be set'
        collection = self._pandas_collection(self.SINGLE_TYPE)
        if collection:
            return collection.columns()
        else:
            return self.get(20231231 , self.SINGLE_TYPE).columns.values

    def acc(self , val : str , date : int , lastn = 1 , pivot = False , ffill = False , year_only = False):
        """Return historical cumulative (YTD) values for ``val``."""
        return self._get_data_acc_hist(self.SINGLE_TYPE , val , date , lastn , pivot , ffill , year_only = year_only)

    def qtr(self , val : str , date : int , lastn = 1 , pivot = False , ffill = False):
        """Return historical single-quarter values for ``val``."""
        return self._get_data_qtr_hist(self.SINGLE_TYPE , val , date , lastn , pivot , ffill)

    def ttm(self , val : str , date : int , lastn = 1 , pivot = False , ffill = False):
        """Return historical trailing-twelve-months values for ``val``."""
        return self._get_data_ttm_hist(self.SINGLE_TYPE , val , date , lastn , pivot , ffill)

    def qoq(self , val : str , date : int , lastn = 1 , pivot = False , ffill = False ,
            qtr_method : QtrMethod | None = None , qoq_method : QoQMethod | None = None):
        """Return historical quarter-on-quarter growth for ``val``."""
        return self._get_data_qoq_hist(self.SINGLE_TYPE , val , date , lastn , pivot , ffill , qtr_method , qoq_method)

    def yoy(self , val : str , date : int , lastn = 1 , pivot = False , ffill = False ,
            qtr_method : QtrMethod | None = None , yoy_method : YoyMethod | None = None):
        """Return historical year-on-year growth for ``val``."""
        return self._get_data_yoy_hist(self.SINGLE_TYPE , val , date , lastn , pivot , ffill , qtr_method , yoy_method)

    def acc_latest(self, val: str, date: int):
        """Return the latest cumulative value per secid."""
        return self._get_data_acc_latest(self.SINGLE_TYPE , val, date)

    def qtr_latest(self, val: str, date: int):
        """Return the latest single-quarter value per secid."""
        return self._get_data_qtr_latest(self.SINGLE_TYPE , val, date)

    def ttm_latest(self, val: str, date: int):
        """Return the latest TTM value per secid."""
        return self._get_data_ttm_latest(self.SINGLE_TYPE , val, date)

    def qoq_latest(self, val: str, date: int , qtr_method : QtrMethod | None = None , qoq_method : QoQMethod | None = None):
        """Return the latest QoQ growth rate per secid."""
        return self._get_data_qoq_latest(self.SINGLE_TYPE , val, date , qtr_method , qoq_method)

    def yoy_latest(self, val: str, date: int , qtr_method : QtrMethod | None = None , yoy_method : YoyMethod | None = None):
        """Return the latest YoY growth rate per secid."""
        return self._get_data_yoy_latest(self.SINGLE_TYPE , val, date , qtr_method , yoy_method)
    
class IndicatorDataAccess(FDataAccess):
    """
    Per-share and ratio indicators (EPS, gross margin, FCFE, ROIC, etc.) from
    ``financial/indicator``.  Exported as ``INDI``.
    """
    SINGLE_TYPE = 'indicator'
    FROZEN_QTR_METHOD  : QtrMethod | None = None
    DEFAULT_QTR_METHOD : QtrMethod = 'diff'

    def acc(self , val : str , date : int , lastn = 1 , pivot = False , ffill = False , 
            qtr_method : QtrMethod | None = None , year_only = False):
        return self._get_data_acc_hist(self.SINGLE_TYPE , val , date , lastn , pivot , ffill , qtr_method , year_only)
    
    def qtr(self , val : str , date : int , lastn = 1 , pivot = False , ffill = False , qtr_method : QtrMethod | None = None):
        return self._get_data_qtr_hist(self.SINGLE_TYPE , val , date , lastn , pivot , ffill , qtr_method)

    def ttm(self , val : str , date : int , lastn = 1 , pivot = False , ffill = False , 
            qtr_method : QtrMethod | None = None):
        return self._get_data_ttm_hist(self.SINGLE_TYPE , val , date , lastn , pivot , ffill , qtr_method)
    
    def qoq(self , val : str , date : int , lastn = 1 , pivot = False , ffill = False , 
            qtr_method : QtrMethod | None = None , qoq_method : QoQMethod | None = None):
        return self._get_data_qoq_hist(self.SINGLE_TYPE , val , date , lastn , pivot , ffill , qtr_method , qoq_method)
    
    def yoy(self , val : str , date : int , lastn = 1 , pivot = False , ffill = False , 
            qtr_method : QtrMethod | None = None , yoy_method : YoyMethod | None = None):
        return self._get_data_yoy_hist(self.SINGLE_TYPE , val , date , lastn , pivot , ffill , qtr_method , yoy_method)
    
    def qtr_latest(self, val: str, date: int , qtr_method : QtrMethod | None = None):
        return self._get_data_qtr_latest(self.SINGLE_TYPE , val, date , qtr_method)
    
    def ttm_latest(self, val: str, date: int , qtr_method : QtrMethod | None = None):
        return self._get_data_ttm_latest(self.SINGLE_TYPE , val, date , qtr_method)
    
    def qoq_latest(self, val: str, date: int , qtr_method : QtrMethod | None = None , qoq_method : QoQMethod | None = None):
        return self._get_data_qoq_latest(self.SINGLE_TYPE , val, date , qtr_method , qoq_method)
    
    def yoy_latest(self, val: str, date: int , qtr_method : QtrMethod | None = None , yoy_method : YoyMethod | None = None):
        return self._get_data_yoy_latest(self.SINGLE_TYPE , val, date , qtr_method , yoy_method)

class BalanceSheetAccess(FDataAccess):
    """
    Balance sheet data from ``financial/balance``.  Uses ``'exact'`` quarter
    method (balance sheet items are point-in-time, not cumulative).  Exported as ``BS``.
    """
    SINGLE_TYPE = 'balance'
    FROZEN_QTR_METHOD = 'exact'
    DEFAULT_QTR_METHOD : QtrMethod = 'exact'
    DEFAULT_QOQ_METHOD : QoQMethod = 'acc'
    DEFAULT_YOY_METHOD : YoyMethod = 'acc'
    ANN_DATA_COL : str = 'f_ann_date'

class CashFlowAccess(FDataAccess):
    """
    Cash-flow statement data from ``financial/cashflow``.  Uses ``'diff'``
    quarter method (cumulative YTD flows).  Exported as ``CF``.
    """
    SINGLE_TYPE = 'cashflow'
    FROZEN_QTR_METHOD = 'diff'
    DEFAULT_QTR_METHOD : QtrMethod = 'diff'
    ANN_DATA_COL : str = 'f_ann_date'

class IncomeStatementAccess(FDataAccess):
    """
    Income statement data from ``financial/income``.  Uses ``'diff'``
    quarter method (cumulative YTD income items).  Exported as ``IS``.
    """
    SINGLE_TYPE = 'income'
    FROZEN_QTR_METHOD = 'diff'
    DEFAULT_QTR_METHOD : QtrMethod = 'diff'
    ANN_DATA_COL : str = 'f_ann_date'
  
class FinancialDataAccess(FDataAccess):
    """
    Supplementary financial tables (dividend, disclosure schedule, earnings
    express, earnings forecast, main business breakdown) from ``financial``.
    Exported as ``FINA``.  Does not have a ``SINGLE_TYPE``.
    """
    DB_KEYS = {
        'dividend' : 'dividend' ,
        'disclosure' : 'disclosure' ,
        'express' : 'express' ,
        'forecast' : 'forecast' ,
        'mainbz' : 'mainbz'
    }

    def observable(self, data_type: str, quarters: tuple[int, ...], date: int) -> pd.DataFrame:
        """Read event or segment data observable at the given date."""
        policy = _reviewed_pit()
        if policy is None:
            raise RuntimeError('Versioned auxiliary inputs require the reviewed financial policy')
        return policy.auxiliary(data_type, quarters, date)

INDI = IndicatorDataAccess()
BS   = BalanceSheetAccess()
CF   = CashFlowAccess()
IS   = IncomeStatementAccess()
FINA = FinancialDataAccess()
_STATEMENTS = {'balance': BS, 'cashflow': CF, 'income': IS}


def _reviewed_pit() -> FinancialPIT | None:
    versions = active_financial_versions() if _current_rules() and not _V2_INPUTS.get() else None
    return FinancialPIT(versions, FDataAccess.supplements) if versions is not None else None


def _whole_values(policy: FinancialPIT, table: str, period: int, date: int, fields: tuple[str, ...], *,
                  computed_statement: bool = False) -> pd.DataFrame:
    chosen, conflicts = policy.statement(table, period, date, general_only=computed_statement)
    for _, group in conflicts.groupby(_PIT_KEYS, sort=False):
        secid, end = int(group.secid.iloc[0]), int(group.end_date.iloc[0])
        fields_in_conflict = [name for name in statement_fields(group) if group[name].nunique(dropna=False) > 1]
        detail = group.assign(_whole_row=[source_row_digest(row) for row in group.to_dict('records')],
                              _whole_fields='|'.join(fields_in_conflict))
        _blocked_candidates(table, '_whole_row', secid, end, int(group.available_date.iloc[0]), detail, date)
    if 'core_rd_exp' in fields and not chosen.empty:
        cols = chosen.reindex(columns=['comp_type', 'admin_exp', 'total_cogs', 'rd_exp'])
        included = (period < 20180930) & cols.comp_type.astype(str).eq('1') & cols.admin_exp.notna()
        chosen = chosen.assign(core_rd_exp=cols.rd_exp.mask(included & cols.total_cogs.notna() & cols.rd_exp.isna(), 0.))
    result = chosen.reindex(columns=[*fields, 'available_date', '_vendor_day', 'ts_code']).copy()
    blocked = chosen.get('_whole_blocked', pd.Series(False, index=chosen.index)).eq(True)
    any_field_blocked = pd.Series(False, index=chosen.index)
    borrowing_blocked = pd.Series(False, index=chosen.index)
    for field in fields:
        marker = f'_withdrawn_{field}'
        rejected = chosen.get(marker, pd.Series(False, index=chosen.index)).eq(True)
        evidence = f'_field_evidence_day_{field}'
        if computed_statement and evidence in chosen:
            rejected |= chosen[evidence].notna() & chosen[evidence].ne(chosen['_vendor_day'])
        if rejected.any():
            result.loc[rejected, field] = np.nan
            if computed_statement and table == 'cashflow' and field not in CASH_FIELDS[:2]:
                borrowing_blocked |= rejected
        any_field_blocked |= rejected
    result = _apply_pit_mask(result, blocked)
    result.attrs[_PIT_BLOCKED] = frozenset(result.index[(blocked | any_field_blocked).to_numpy()])
    if computed_statement:
        result['_borrowing_blocked'] = blocked | borrowing_blocked
    return result


def _fill_filing_gaps(access: FDataAccess, table: str, quarters: tuple[int, ...], rows: pd.DataFrame,
                      field: str = '') -> pd.DataFrame:
    """Offer recovered disclosures only before the first existing version, including nulls and ties."""
    supplements = access.supplements
    if supplements is None or supplements.recovered is None:
        return rows
    extra = supplements.recovered.filings(table, quarters)
    if extra.empty:
        return rows
    if field:
        if field == 'core_rd_exp':
            included = (extra.end_date.lt(20180930) & extra.comp_type.eq('1')
                        & extra.admin_exp.notna() & extra.total_cogs.notna() & extra.rd_exp.isna())
            extra = extra.assign(core_rd_exp=extra.rd_exp.mask(included, 0.))
        if field not in extra:
            return rows
        extra = extra.loc[extra[field].notna(), [*_PIT_KEYS, 'ann_date', '_flag', 'ts_code', 'comp_type',
                                                  field, '_until', 'published']].rename(
            columns={'published': 'published_date'})
    else:
        extra = extra.loc[extra.comp_type.eq('1')].reindex(columns=list(dict.fromkeys([*rows.columns, '_until'])))
    if extra.empty:
        return rows
    if rows.empty:
        return extra.reset_index(drop=True)
    # Match both codes of transferred issuers without changing the as-of output code.
    codes = set(extra.secid)
    for code, period in extra[_PIT_KEYS].itertuples(index=False, name=None):
        if pair := supplements.issuer_transition(code, period):
            codes.update(pair[:2])
    existing = rows.loc[rows.secid.isin(codes), [*_PIT_KEYS, 'ann_date']]
    if not existing.empty:
        first = supplements.alias(existing, 99991231).groupby(_PIT_KEYS).ann_date.min()
        keys = pd.MultiIndex.from_frame(supplements.alias(extra, 99991231)[_PIT_KEYS])
        cutoff = first.reindex(keys).fillna(99991231).to_numpy()
        extra = extra.loc[extra.ann_date.to_numpy() < cutoff]
    return rows if extra.empty else pd.concat([rows, extra], ignore_index=True)


def _prepare_filings(
    access: FDataAccess, quarters: tuple[int, ...], table: str, field: str, *, missing_field_ok: bool = False,
) -> pd.DataFrame:
    source = 'rd_exp' if table == 'income' and field == 'core_rd_exp' else field
    supplements = access.supplements
    extra = supplements.field_rows(table, source, quarters) if supplements is not None else pd.DataFrame()
    extra = extra.rename(columns={source: field})
    raw = access.gets(list(quarters), table, rename_date_key='end_date')
    if raw.empty or (missing_field_ok and field not in raw):
        return _with_available_date(_fill_filing_gaps(access, table, quarters, extra, field))
    if source != field:
        # Before separate presentation, administrative expenses included R&D.
        # This adjustment applies only to the incremental cost in core profit.
        included = ((raw.index < 20180930) & raw.comp_type.astype(str).eq('1')
                    & raw.admin_exp.notna() & raw.total_cogs.notna() & raw.rd_exp.isna())
        raw = raw.assign(core_rd_exp=raw.rd_exp.mask(included, 0.))
    raw = _vendor_availability(canonical_dates(raw, access.ANN_DATA_COL, periods=raw.index.to_series()))
    fields = ['secid', 'available_date', 'published_date', 'date_quality', 'update_flag', field]
    if '_vendor_order' in raw:
        fields.extend(('_vendor_order', '_until'))
    fields.extend(key for key in ('ts_code', 'comp_type') if key in raw)
    if table == 'income' and field in _INCOME_CHECKS:
        witnesses = (('admin_exp', 'sell_exp', 'fin_exp') if field in ('core_rd_exp', 'rd_exp')
                     else ('ebit', 'ebitda', 'other_bus_cost', 'assets_impair_loss'))
        if field in ('ebit', 'ebitda') and _current_rules():
            if not _V2_INPUTS.get():
                evidence = raw.drop(columns=['published_date', 'available_date', 'date_quality', '_row_digest',
                                             '_version_issuer', AVAILABLE_FROM, REPLACED_FROM, '_vendor_order', '_until'],
                                    errors='ignore')
                if '_profit_row' in (signed := identify_profit_rows(evidence)):
                    raw = raw.assign(_profit_row=signed['_profit_row'])
                witnesses += ('_profit_row',)
            if 'ann_date' in raw and access.ANN_DATA_COL != 'ann_date':
                raw = raw.rename(columns={'ann_date': 'vendor_ann_date'})
            witnesses += ('vendor_ann_date', 'fin_exp', 'fin_exp_int_exp', 'fin_exp_int_inc', 'forex_gain',
                          'invest_income', 'fv_value_chg_gain', 'oper_cost', 'biz_tax_surchg', 'rd_exp',
                          'sell_exp', 'admin_exp', 'total_cogs', 'revenue', 'n_income_attr_p')
        fields.extend(key for key in (*EARNINGS_EVIDENCE, *witnesses) if key in raw and key != field)
    if table == 'indicator':
        evidence = {'profit_dedt': ('extra_item',), 'fcfe': ('fcff',), 'roic': ('ebit', 'invest_capital'),
                    'invest_capital': ('interestdebt',)}
        fields.extend(key for key in evidence.get(field, ()) if key in raw)
    rows = (raw[fields].assign(ann_date=raw.get('_vendor_order', raw.available_date)).reset_index()
            .dropna(subset=['available_date', 'end_date']).astype({'end_date': int, 'ann_date': int}))
    rows = rows.assign(_flag=pd.to_numeric(rows['update_flag'], errors='coerce').fillna(-1)).drop(columns='update_flag')
    if not extra.empty:
        rows = pd.concat([rows, extra], ignore_index=True)
    rows = _fill_filing_gaps(access, table, quarters, rows, field)
    exclusions = ()
    if supplements is not None:
        kept = supplements.exclude_vendor_fields(table, source, rows)
        if len(kept) < len(rows):
            dropped = rows.loc[rows.index.difference(kept.index), [*_PIT_KEYS, 'ann_date']]
            exclusions = tuple(dropped.itertuples(index=False, name=None))
        rows = kept
    if exclusions:
        rows.attrs[_EXCLUDED_DATES] = exclusions
    return _with_available_date(rows)


def _with_available_date(rows: pd.DataFrame) -> pd.DataFrame:
    if rows.empty or 'ann_date' not in rows:
        return rows
    # JSON and recovered Feather files carry the compatibility cutoff in ann_date.
    available = rows.get('available_date', rows.ann_date).fillna(rows.ann_date).astype('int64')
    published = rows.published_date.astype('Int64') if 'published_date' in rows else pd.Series(
        pd.NA, index=rows.index, dtype='Int64')
    return rows.assign(published_date=published, available_date=available)


def _statement_rows(access: FDataAccess, period: int, fields: tuple[str, ...]) -> pd.DataFrame:
    raw = access.get(period, access.SINGLE_TYPE)
    evidence = INCOME_EVIDENCE if fields == INCOME_FIELDS else ()
    columns = ['secid', 'end_date', 'ann_date', '_flag', 'ts_code', *fields, *evidence]
    if raw.empty:
        rows = pd.DataFrame(columns=columns).astype(dict.fromkeys((*fields, *evidence), 'float64'))
        return _fill_filing_gaps(access, access.SINGLE_TYPE, (period,), rows)
    raw = raw.loc[raw.comp_type.astype(str).eq('1') & raw.report_type.astype(str).eq('1')]
    normalized = _vendor_availability(canonical_dates(raw, access.ANN_DATA_COL))
    if '_vendor_order' in normalized:
        columns.extend(('_vendor_order', '_until', 'available_date'))
    rows = normalized.assign(end_date=period, ann_date=normalized.get('_vendor_order', normalized.available_date),
                      _flag=pd.to_numeric(raw['update_flag'], errors='coerce').fillna(-1))
    rows = rows.reindex(columns=columns).reset_index(drop=True)
    for field in ('ann_date', *fields, *evidence):
        rows[field] = pd.to_numeric(rows[field], errors='coerce')
    rows = rows.dropna(subset=['ann_date']).astype({'ann_date': int})
    rows = _fill_filing_gaps(access, access.SINGLE_TYPE, (period,), rows)
    if access.supplements is not None:
        for field in fields:
            valid = access.supplements.exclude_vendor_fields(access.SINGLE_TYPE, field, rows)
            if len(valid) < len(rows):
                rows[f'_exclude_{field}'] = ~rows.index.isin(valid.index)
    return _with_available_date(rows) if 'available_date' in rows else rows


def _review_statement_inputs(latest: pd.DataFrame, fields: tuple[str, ...], table: str, date: int) -> pd.DataFrame:
    """Apply reviewed fields without turning withdrawals into ordinary blank financing lines."""
    supplements = FDataAccess.supplements
    latest = latest.copy()
    latest['_borrowing_blocked'] = False
    if latest.empty or supplements is None:
        return latest
    period = int(latest.end_date.iloc[0])
    for field in sorted(supplements.reviewed_fields(table, fields)):
        excluded = f'_exclude_{field}'
        extra = supplements.field_rows(table, field, (period,))
        if extra.empty and excluded not in latest:
            continue
        blocked = latest[excluded].copy() if excluded in latest else pd.Series(False, index=latest.index)
        if not extra.empty:
            visible = supplements.alias(extra.loc[extra.ann_date.le(date)], date)
            visible = visible.loc[visible.ann_date.eq(visible.groupby('secid').ann_date.transform('max'))]
            # A field-only review cannot create a complete filing at another date.
            # A newer unmatched correction blocks the stale field until a matching statement arrives.
            reviewed = visible.groupby('secid').agg({'ann_date': 'first', field: 'first'})
            ambiguous = visible.groupby('secid')[field].nunique(dropna=False).gt(1)
            reviewed.loc[ambiguous, field] = np.nan
            days = latest.secid.map(reviewed.ann_date)
            same = latest.ann_date.eq(days)
            latest.loc[same, field] = latest.loc[same, 'secid'].map(reviewed[field])
            blocked = (blocked & ~same) | (same & latest[field].isna()) | latest.ann_date.lt(days)
        latest.loc[blocked, field] = np.nan
        if table == 'cashflow' and field not in CASH_FIELDS[:2]:
            latest.loc[blocked, '_borrowing_blocked'] = True
    return latest


def _earnings_inputs(access: FDataAccess, period: int, date: int, fields: tuple[str, ...]) -> pd.DataFrame:
    if (policy := _reviewed_pit()) is not None:
        selected = _whole_values(policy, access.SINGLE_TYPE, period, date, fields, computed_statement=True)
        if 'use_right_asset_dep' in fields:
            selected.loc[selected['_borrowing_blocked'], list(fields)] = np.nan
        return selected.rename(columns={'_vendor_day': 'ann_date'})
    rows = _statement_rows(access, period, fields)
    visible, latest = _latest_filings(rows, date)
    latest = _review_statement_inputs(latest, fields, access.SINGLE_TYPE, date)
    if 'use_right_asset_dep' in fields:
        # A withdrawal cannot be interpreted as an undisclosed, optional zero.
        latest.loc[latest['_borrowing_blocked'], list(fields)] = np.nan
    columns = ['ann_date', 'ts_code', *fields]
    distinct = latest[[*_PIT_KEYS, *columns]].drop_duplicates()
    ambiguous = distinct.duplicated(_PIT_KEYS, keep=False)
    for _, group in distinct.loc[ambiguous].groupby(_PIT_KEYS):
        if group.ts_code.nunique(dropna=False) > 1:
            preferred = _resolve_pit_tie(group, visible.loc[visible.secid.eq(group.secid.iloc[0])])
            if len(preferred) == 1:
                distinct.loc[group.index, columns] = preferred.iloc[0][columns].to_numpy()
                ambiguous.loc[group.index] = False
                continue
        for field in columns[1:]:
            if group[field].nunique(dropna=False) > 1:
                _blocked_candidates(access.SINGLE_TYPE, field, int(group.secid.iloc[0]), period,
                                    int(group.ann_date.iloc[0]), group, date)
    distinct.loc[ambiguous, list(fields)] = np.nan
    return distinct.drop_duplicates(_PIT_KEYS).set_index(_PIT_KEYS)


def _computed_earnings_at(date: int, quarters: tuple[int, ...], field: str) -> pd.DataFrame:
    frames = []
    for period in quarters:
        if period < EARNINGS_START:
            continue
        income = _earnings_inputs(IS, period, date, ('total_profit', 'fin_exp_int_exp'))
        cash = None
        if field == 'computed_ebitda':
            cash = _earnings_inputs(CF, period, date, (*DEPRECIATION, 'use_right_asset_dep'))
        frames.append(calculated_earnings(income, cash)[[field]])
    if not frames:
        return pd.DataFrame(index=pd.MultiIndex.from_arrays([[], []], names=_PIT_KEYS), columns=[field], dtype=float)
    return pd.concat(frames).sort_index()


def _free_cash_filing(rows: pd.DataFrame, fields: tuple[str, ...], date: int) -> pd.DataFrame:
    table = 'income' if fields == INCOME_FIELDS else 'cashflow'
    visible, latest = _latest_filings(rows, date)
    latest = _review_statement_inputs(latest, fields, table, date)
    payload = ['ann_date', *fields, '_borrowing_blocked']
    selected = latest.drop_duplicates(_PIT_KEYS).set_index(_PIT_KEYS)[payload].sort_index()
    ties = latest.loc[latest.duplicated(_PIT_KEYS, keep=False)]
    if not ties.empty:
        different = ties.groupby(_PIT_KEYS, sort=False)[payload].nunique(dropna=False).gt(1).any(axis=1)
        ties = ties.loc[pd.MultiIndex.from_frame(ties[_PIT_KEYS]).isin(different.index[different])]
    for key, group in ties.groupby(_PIT_KEYS, sort=False):
        secid, period = int(group.secid.iloc[0]), int(group.end_date.iloc[0])
        if group.ts_code.nunique(dropna=False) > 1:
            group = _resolve_pit_tie(group, visible.loc[visible.secid.eq(secid)])
        row, conflicts = resolve_input_tie(group, fields)
        selected.loc[key, payload] = row[payload].tolist()
        for field in conflicts:
            _blocked_candidates(table, field, secid, period, int(row.ann_date), group, date)
    return selected


def _free_cash_inputs(period: int) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    if (policy := _reviewed_pit()) is not None:
        events = policy.dates('cashflow', period) | policy.dates('income', period)
        return pd.DataFrame(), pd.DataFrame(), np.asarray(sorted(events), dtype=int)
    cash = _statement_rows(CF, period, CASH_FIELDS)
    income = _statement_rows(IS, period, INCOME_FIELDS)
    events = np.union1d(cash.ann_date.to_numpy(dtype=int), income.ann_date.to_numpy(dtype=int))
    for rows in (cash, income):
        for field in ('available_date', '_until'):
            if field in rows:
                events = np.union1d(events, rows[field].dropna().to_numpy(dtype=int))
    if CF.supplements is not None:
        for table in ('cashflow', 'income'):
            events = np.union1d(events, np.asarray(CF.supplements.events(table, (period,)), dtype=int))
    return cash, income, events


def _free_cash_period(period: int, date: int) -> pd.DataFrame:
    if (policy := _reviewed_pit()) is not None:
        def read(table: str, fields: tuple[str, ...]) -> pd.DataFrame:
            result = _whole_values(policy, table, period, date, fields, computed_statement=True)
            return result.rename(columns={'_vendor_day': 'ann_date'})

        return free_cash_flow(read('cashflow', CASH_FIELDS), read('income', INCOME_FIELDS))
    cache = _observation_cache.get()
    load = cache[4] if cache is not None else _free_cash_inputs
    cash, income, _ = load(period)
    return free_cash_flow(_free_cash_filing(cash, CASH_FIELDS, date),
                          _free_cash_filing(income, INCOME_FIELDS, date))


def _free_cash_flow_at(date: int, quarters: tuple[int, ...]) -> pd.DataFrame:
    cache = _observation_cache.get()
    frames = []
    for period in quarters:
        if period < FREE_CASH_FLOW_START:
            continue
        if cache is None:
            frames.append(_free_cash_period(period, date))
        else:
            _, _, events = cache[4](period)
            last = events.searchsorted(date, side='right') - 1
            if last >= 0:
                frames.append(cache[5](period, int(events[last])))
    if frames:
        return pd.concat(frames).sort_index()
    index = pd.MultiIndex.from_arrays([[], []], names=_PIT_KEYS)
    return pd.DataFrame(index=index, columns=sorted(_FREE_CASH_FIELDS), dtype=float)


def report_free_cash_coverage(date: int) -> None:
    """Audit actual PIT outputs across visible general-enterprise filings, including reporting season."""
    for period in CALENDAR.qe_trailing(date, 2):
        values = _free_cash_flow_at(date, (int(period),))
        if values.empty:
            continue
        counts = values.count()
        details = ', '.join(f'{key}={count}/{len(values)}' for key, count in counts.items())
        message = f'Computed cash flow {period} as of {date}: {details}'
        if len(values) >= 100 and counts.min() < .1 * len(values):
            Logger.warning(message)
        else:
            Logger.info(message)


def _latest_observation(expression: str, method: QtrMethod, day: int) -> pd.Series:
    return FinData(expression, **({'qtr_method': method} if expression.startswith('indi@') else {})).get_latest(day)


def _disclosure_dates(access: FDataAccess, quarters: tuple[int, ...]) -> np.ndarray:
    if (policy := _reviewed_pit()) is not None:
        events = set(quarters)
        for period in quarters:
            events.update(policy.dates(access.SINGLE_TYPE, period))
        return np.asarray(sorted(events), dtype=int)
    rows = access.gets(list(quarters), access.SINGLE_TYPE)
    events = np.asarray(quarters, dtype=int)
    if not rows.empty:
        dated = canonical_dates(rows, access.ANN_DATA_COL)
        announced = dated.loc[dated.secid.ge(0), 'available_date'].dropna()
        events = np.union1d(events, announced.to_numpy(dtype=int))
        for field in (AVAILABLE_FROM, REPLACED_FROM):
            if field in rows:
                events = np.union1d(events, rows[field].dropna().to_numpy(dtype=int))
    if access.supplements is not None:
        events = np.union1d(events, np.asarray(access.supplements.events(access.SINGLE_TYPE, quarters), dtype=int))
    return events


_observation_cache: ContextVar[tuple[
    Callable[[str, QtrMethod, int], pd.Series],
    Callable[[FDataAccess, tuple[int, ...]], np.ndarray],
    Callable[[FDataAccess, tuple[int, ...], str, str], pd.DataFrame],
    Callable[[int, tuple[int, ...]], pd.DataFrame],
    Callable[[int], tuple[pd.DataFrame, pd.DataFrame, np.ndarray]],
    Callable[[int, int], pd.DataFrame],
] | None] = ContextVar('financial_observation_cache', default=None)


@contextmanager
def strict_financial_history():
    """Use the original policy and private cache for the ongoing replay or actual disclosure events."""
    cache = _observation_cache.set(None)
    try:
        with _single_value_policy(), financial_observation_cache():
            yield
    finally:
        _observation_cache.reset(cache)


def uses_strict_financial_history() -> bool:
    """Identify frozen replay and disclosure-only callers."""
    return _LEGACY_HISTORY.get()


@contextmanager
def prior_financial_selection(*, server: bool = False):
    """Compare the two preceding selection policies without sharing cached observations."""
    token = _SELECTION.set('server' if server else 'prior')
    cache = _observation_cache.set(None)
    try:
        with financial_observation_cache():
            yield
    finally:
        _observation_cache.reset(cache)
        _SELECTION.reset(token)


@contextmanager
def financial_replay_legacy_inputs():
    """Keep older replays on their disclosure inputs and private caches."""
    partitions = _LEGACY_PARTITIONS.set({})
    cache = _observation_cache.set(None)
    try:
        yield
    finally:
        _observation_cache.reset(cache)
        _LEGACY_PARTITIONS.reset(partitions)


def uses_legacy_financial_inputs() -> bool:
    """Tell worker processes whether to use the older supplement set."""
    return _LEGACY_PARTITIONS.get() is not None


@contextmanager
def financial_replay_v2_inputs():
    """Reproduce retired v2 inputs for isolated comparisons."""
    token = _V2_INPUTS.set(True)
    try:
        with financial_replay_legacy_inputs():
            yield
    finally:
        _V2_INPUTS.reset(token)


@contextmanager
def frozen_financial_replay():
    """Pin both input selection and dependent event formulas to the frozen ledger."""
    token = _FROZEN_REPLAY.set(True)
    try:
        with financial_replay_legacy_inputs(), strict_financial_history():
            yield
    finally:
        _FROZEN_REPLAY.reset(token)


def uses_frozen_financial_replay() -> bool:
    """Identify calculations that share receipts with the earlier formula revision."""
    return _FROZEN_REPLAY.get()


@contextmanager
def financial_observation_cache(*, after_snapshot: Callable[[], None] | None = None):
    """Share bounded as-of snapshots inside an update attempt."""
    if _observation_cache.get() is not None:
        yield
        return
    def observe(expression: str, method: QtrMethod, day: int) -> pd.Series:
        result = _latest_observation(expression, method, day)
        if after_snapshot is not None:
            after_snapshot()
        return result

    token = _observation_cache.set((lru_cache(maxsize=3072)(observe),
                                    lru_cache(maxsize=64)(_disclosure_dates),
                                    lru_cache(maxsize=24)(_prepare_filings),
                                    lru_cache(maxsize=4)(_free_cash_flow_at),
                                    lru_cache(maxsize=24)(_free_cash_inputs),
                                    lru_cache(maxsize=512)(_free_cash_period)))
    try:
        with financial_pit_cache():
            yield
    finally:
        _observation_cache.reset(token)


class FinData:
    """
    Expression-based financial data evaluator.

    Parses a ``@``-delimited DSL string like
    ``'is@revenue@ttm / bs@total_assets@acc'`` and evaluates it by dispatching
    each token to the corresponding ``IS``, ``CF``, ``INDI``, or ``BS`` singleton
    and combining via Python ``eval``.

    Token format: ``<statement>@<field>@<transform>``
    - ``statement`` : ``is`` / ``cf`` / ``indi`` / ``bs``
    - ``field``     : column name in the corresponding table
    - ``transform`` : ``ttm`` / ``qtr`` / ``acc`` / ``yoy`` / ``qoq``

    A set of short-form aliases (``ta``, ``sales``, ``npro``, etc.) are expanded
    by ``reserved_numerator`` before parsing.
    """
    def __init__(self , expression : str , **kwargs):
        """
        Parameters
        ----------
        expression : str
            DSL expression string (e.g. ``'is@revenue@ttm / bs@total_assets@acc'``).
        **kwargs
            Default keyword arguments forwarded to the underlying accessor calls
            (e.g. ``qtr_method='exact'``).
        """
        self.expression = expression
        self.kwargs = kwargs

    @classmethod
    def reserved_numerator(cls , expr : str , kwargs):
        """
        Expand short-form signal aliases to their full ``statement@field`` form.

        Also injects the correct ``qtr_method`` for certain indicators
        (e.g. ``'gp'`` → ``qtr_method='diff'``; ``'tangible_asset'`` → ``'exact'``).
        """
        first_signal = expr.split('@')[0]
        reserved_signals = {
            'ta'        : 'bs@total_assets' ,
            'equ'       : 'bs@total_hldr_eqy_exc_min_int' ,
            'liab'      : 'bs@total_liab' ,

            'sales'     : 'is@revenue' ,
            'oper_np'   : 'is@operate_profit' ,
            'total_np'  : 'is@total_profit' ,
            'npro'      : 'is@n_income_attr_p' ,
            'ebit'      : 'is@ebit' ,
            'ebitda'    : 'is@ebitda' ,
            'computed_ebit': 'is@computed_ebit',
            'computed_ebitda': 'is@computed_ebitda',
            'tax'       : 'is@income_tax' ,
            
            'ncfo'      : 'cf@n_cashflow_act' ,
            'ncfi'      : 'cf@n_cashflow_inv_act' ,
            'ncff'      : 'cf@n_cash_flows_fnc_act' ,
            'incfo'     : 'cf@c_inf_fr_operate_a' ,
            'incfi'     : 'cf@stot_inflows_inv_act' ,
            'incff'     : 'cf@stot_cash_in_fnc_act' ,
            'outcfo'    : 'cf@st_cash_out_act' ,
            'outcfi'    : 'cf@stot_out_inv_act' ,
            'outcff'    : 'cf@stot_cashout_fnc_act' ,


            'dedt'      : 'indi@profit_dedt' ,
            'eps'       : 'indi@eps' ,
            'gp'        : 'indi@gross_margin' ,
            'fcf'       : 'cf@fcf' ,
            'fcff'      : 'cf@fcff' ,
            'fcfe'      : 'cf@fcfe' ,
            'roic'      : 'indi@roic' ,

            'tangible_asset' : 'indi@tangible_asset' ,
        }
        if first_signal not in reserved_signals:
            ...
        else:
            expr = expr.replace(f'{first_signal}@' , f'{reserved_signals[first_signal]}@')
            if first_signal in ['gp' , 'dedt' , 'eps' , 'roic']:
                kwargs['qtr_method'] = 'diff'
            elif first_signal in ['tangible_asset']:
                kwargs['qtr_method'] = 'exact'
        return expr , kwargs
    
    def parse_and_eval(self , date : int , category : FsCat , **kwargs):
        """
        Parse the expression, evaluate each token via the financial singletons,
        and combine results using Python ``eval``.

        Each ``@``-delimited token is replaced by ``dfs[i]`` in the expression
        string before evaluation.  The result is a ``pd.Series`` (for ``'latest'``)
        or ``pd.DataFrame`` (for ``'hist'``).
        """
        pattern = re.compile(r'([a-zA-Z!@#$_@0-9]+)')
        items = pattern.findall(self.expression)
        repls = {item:f'dfs[{i}]' for i , item in enumerate(items)}
        reprs = {}
        dfs : list[pd.Series | pd.DataFrame] = []
        trace_periods = category == 'latest' and len(set(items)) > 1 and not _LEGACY_HISTORY.get()
        token = _TRACE_LATEST_PERIODS.set(trace_periods)
        try:
            for item in items:
                expr , kwgs = self.reserved_numerator(item , self.kwargs | kwargs)
                fstatement , fval , ftype = expr.split('@')
                reprs[item] = fval
                assert fstatement in get_args(FSType) , fstatement
                assert ftype in get_args(FsOper) , ftype
                if ftype == 'acc':
                    kwgs.pop('qtr_method', None)
                df = self._f_func(fstatement , ftype , category)(fval , date , **kwgs)
                if isinstance(df , pd.DataFrame) and df.shape[1] == 1 and isinstance(df.columns[0] , str):
                    df = df.iloc[:,0]
                dfs.append(df)
        finally:
            _TRACE_LATEST_PERIODS.reset(token)

        python_expression = pattern.sub(lambda x:repls[x.group()], self.expression)
        naming_expression = pattern.sub(lambda x:reprs[x.group()], self.expression)

        try:
            result = eval(python_expression)
            if isinstance(result, (pd.Series, pd.DataFrame)):
                result = result.where(np.isfinite(result))
                if trace_periods:
                    estimated = frozenset().union(*(df.attrs.get(_ESTIMATED, ()) for df in dfs))
                    if estimated:
                        periods = pd.concat([pd.Series(dict(df.attrs.get(_LATEST_PERIODS, ())), dtype=float)
                                             for df in dfs], axis=1).reindex(result.index)
                        mismatched = periods.max(axis=1).ne(periods.min(axis=1))
                        result = result.mask(mismatched & result.index.isin(estimated))
                    result.attrs.pop(_LATEST_PERIODS, None)
                if category == 'hist':
                    estimated = frozenset().union(*(df.attrs.get(_ESTIMATED, ()) for df in dfs))
                    blocked = frozenset().union(*(df.attrs.get(_PIT_BLOCKED, ()) for df in dfs))
                    protected = frozenset().union(*(df.attrs.get(_DISCLOSURE_BLOCKED, ()) for df in dfs))
                    if protected:
                        result.attrs[_DISCLOSURE_BLOCKED] = _BlockedKeys(result.index[result.index.isin(protected)])
                    mask = result.index.isin(blocked) if blocked else None
                    if mask is not None:
                        if isinstance(result, pd.Series):
                            result = result.mask(mask)
                        else:
                            result = result.mask(pd.Series(mask, index=result.index))
                        result.attrs[_PIT_BLOCKED] = blocked
                    if estimated:
                        present = result.notna() if isinstance(result, pd.Series) else result.notna().any(axis=1)
                        result.attrs[_ESTIMATED] = _BlockedKeys(result.index[present & result.index.isin(estimated)])
            if isinstance(result , pd.Series): 
                result.name = naming_expression
        except Exception as e:
            raise ValueError(f"Invalid expression: {e}")
        
        return result
    
    @classmethod
    def _f_func(
        cls , fstatement : FSType | str , ftype : FsOper | str , category : FsCat):
        """
        Resolve the callable method from the correct singleton.

        Maps ``(fstatement, ftype, category)`` to the appropriate
        ``<singleton>.<ftype>_latest`` or ``<singleton>.<ftype>`` method.
        """
        f_source = {'is' : IS , 'cf' : CF , 'indi' : INDI , 'bs' : BS}[fstatement]
        if category == 'latest':
            return getattr(f_source , f'{ftype}_latest')
        elif category == 'hist':
            return getattr(f_source , f'{ftype}')
        else: 
            raise ValueError(f'invalid category: {category}')

    def get_latest(self , date : int , new_name : str | None = None) -> pd.Series:
        """
        Evaluate the expression and return the latest value per secid as a Series.

        Optionally renames the Series to ``new_name``.
        """
        val = self.parse_and_eval(date , 'latest')
        if isinstance(val , pd.DataFrame): 
            val = val.iloc[:,0]
        assert isinstance(val , pd.Series) , f'invalid latest value: {val}'
        if new_name is not None: 
            val.name = new_name
        return val

    @classmethod
    def latest_panel(cls, expression: str, dates: pd.Index, qtr_method: QtrMethod = 'diff', *,
                     absent: float = np.nan) -> pd.DataFrame:
        """Evaluate one financial series at each observation date, reusing unchanged snapshots."""
        if dates.empty:
            return pd.DataFrame(index=dates)
        resolved, _ = cls.reserved_numerator(expression, {})
        source, field, transform = resolved.split('@')
        access = {'is': IS, 'cf': CF, 'indi': INDI, 'bs': BS}[source]
        # The latest transforms request three outputs plus their interpolation and rolling warm-up.
        depth = {'acc': 7, 'qtr': 11, 'ttm': 19}[transform]
        if transform in ('qtr', 'ttm') and not _LEGACY_HISTORY.get() and _estimate_basis(
            access.SINGLE_TYPE, field, access._get_qtr_method(qtr_method),
        ):
            depth += 6
        quarters = CALENDAR.qe_trailing(int(dates.min()), depth, another_date=int(dates.max()))
        cache = _observation_cache.get()
        latest, disclosure = cache[:2] if cache is not None else (_latest_observation, _disclosure_dates)
        events = disclosure(access, tuple(map(int, quarters)))
        if source == 'is' and field in ('computed_ebitda', 'ebit', 'ebitda'):
            events = np.union1d(events, disclosure(CF, tuple(map(int, quarters))))
        if source == 'is' and field in ('ebit', 'ebitda') and _current_rules() and not _V2_INPUTS.get():
            periods = set(quarters)
            starts = [row.start for (_, period, day), row in earnings_review().decisions.items()
                      if period in periods and field in row.fields and row.start > day]
            events = np.union1d(events, np.asarray(starts, dtype=int))
        if source == 'is' and field in ('rd_exp', 'core_rd_exp'):
            events = np.union1d(events, disclosure(INDI, tuple(map(int, quarters))))
        if source == 'cf' and field in ('fcff', 'fcfe'):
            events = np.union1d(events, disclosure(IS, tuple(map(int, quarters))))
        if source == 'indi' and (field != 'invest_capital' or _current_rules()) and (statement := statement_for(field)):
            events = np.union1d(events, disclosure(_STATEMENTS[statement], tuple(map(int, quarters))))
            if _current_rules() and field == 'roic':
                annual = tuple(sorted({(int(period) // 10000 - 1) * 10000 + 1231 for period in quarters}))
                events = np.union1d(events, disclosure(BS, tuple(map(int, quarters)) + annual))
                events = np.union1d(events, disclosure(INDI, annual))
            if uses_period_end_shares(field):
                events = np.union1d(events, disclosure(BS, tuple(map(int, quarters))))
        if len(events) == 0:
            return pd.DataFrame(index=dates)
        previous = events.searchsorted(dates, side='right') - 1
        cutoffs = events[previous.clip(min=0)]
        cutoffs = np.minimum(cutoffs, dates.to_numpy())
        snapshots = {day: latest(expression, qtr_method, int(day)) for day in np.unique(cutoffs)}
        columns = pd.Index(np.unique(np.concatenate([series.index for series in snapshots.values()])))
        aligned = {day: series.reindex(columns, fill_value=absent).to_numpy() for day, series in snapshots.items()}
        return pd.DataFrame([aligned[day] for day in cutoffs], index=dates, columns=columns)
    
    def get_change(self, date: int, lastn: int, shift: int, method: DiffMethod = 'pct') -> pd.DataFrame:
        """Use the requested history length, not its warm-up, to select the estimation policy."""
        with _single_value_policy() if lastn == 1 else nullcontext():
            data = self.get_hist(date, lastn + shift + 1)
            change = financial_change(data, shift, method).reindex(data.index).where(data.notna())
            return change.groupby('secid').tail(lastn)

    def get_hist(self , date : int , lastn : int = 1 , new_name : str | None = None) -> pd.DataFrame:
        """
        Evaluate the expression and return the trailing ``lastn`` quarterly observations
        per secid as a MultiIndex ``(secid, end_date)`` DataFrame.
        """
        val = self.parse_and_eval(date , 'hist' , lastn = lastn)
        if isinstance(val , pd.Series):
            val = val.to_frame()
        assert isinstance(val , pd.DataFrame) , f'invalid hist value: {val}'
        if new_name is not None: 
            val.columns = [new_name]
        return val


@lru_cache(maxsize=4)
def _reviewed_filings(recovered: bool = True, *, include_revisions: bool = True) -> FinancialSupplements:
    """Load reviewed filings when a financial query first needs them."""
    default_data = PATH.resource / 'default_data'
    return FinancialSupplements(
        default_data / 'supplement' / 'financial',
        {access.SINGLE_TYPE: access.ANN_DATA_COL for access in (BS, IS, CF, INDI)},
        issuers=default_data / 'mapping' / 'financial' / 'issuer_history.csv',
        recovered=recovered,
        include_revisions=include_revisions,
    )
