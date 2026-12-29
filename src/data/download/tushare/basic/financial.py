"""Read complete Tushare report periods and audit them before atomic publication."""
from __future__ import annotations

from collections.abc import Callable
import os
from time import perf_counter

import pandas as pd

from src.proj import CALENDAR, DB, Logger
from src.proj.db import Load
from src.proj.db.io.output_lock import output_lock
from src.proj.db.io.vendor_versions import LEGACY_ROW, observed_rows

from .core import TS
from .fetcher import TushareIterateFetcher
from .financial_window import record_download
from .financial_history import IndicatorImportPending, indicator_import_pending, preserve_change, record_pit_change, report_revision
from .financial_store import financial_issuer_aliases, invalid_filing_dates, record_snapshot, vendor_delta

__all__ = ['APIS', 'INDICATOR_FIELDS', 'fetch_period', 'publish_period', 'coverage_issues']

APIS = {
    'indicator': 'fina_indicator_vip', 'income': 'income_vip',
    'balance': 'balancesheet_vip', 'cashflow': 'cashflow_vip',
    'forecast': 'forecast_vip', 'express': 'express_vip', 'dividend': 'dividend',
    'mainbz': 'fina_mainbz_vip', 'disclosure': 'disclosure_date',
}
INDICATOR_FIELDS = ('eps', 'fcff', 'fcfe')
_CORE = {
    'cashflow': ('n_cashflow_act', 'free_cashflow'),
    'indicator': INDICATOR_FIELDS,
    'income': ('n_income_attr_p', 'revenue', 'rd_exp'),
    'balance': ('total_assets', 'total_liab'),
}
_BY_END = {'dividend', 'disclosure'}


def fetch_period(table: str, period: int, request: Callable[..., pd.DataFrame], *,
                 checkpoint: Callable[[], None] | None = None, limit: int | None = None,
                 expected: os.stat_result | None = None, original: bool = False) -> pd.DataFrame:
    """Overlap by one row to verify offsets, including after a short/capped page."""
    if limit is None:
        limit = 10000 if table == 'mainbz' else 2000
    if period % 10000 not in (331, 630, 930, 1231) or limit < 2:
        raise ValueError(f'Invalid report period or page size: {period}, {limit}')
    params = {'end_date' if table in _BY_END else 'period': str(period)}
    if original:
        if table not in ('income', 'balance', 'cashflow'):
            raise ValueError(f'{table} does not support original consolidated statements')
        params['report_type'] = '5'
    destination = ('absent' if expected is None else
                   f'{expected.st_dev}:{expected.st_ino}:{expected.st_mtime_ns}:{expected.st_size}')

    def validate(page: pd.DataFrame):
        if ('ts_code' not in page or 'end_date' not in page or page.ts_code.isna().any()
                or not pd.to_numeric(page.end_date, errors='coerce').fillna(-1).eq(period).all()):
            raise ValueError(f'{table}/{period}: wrong report period or missing ticker')

        if original and ('report_type' not in page or not page.report_type.astype(str).eq('5').all()):
            raise ValueError(f'{table}/{period}: original report filter ignored')

    def pager(**filters):
        return TushareIterateFetcher(
            f'financial_{table}', request, limit, request_name=APIS[table], already_locked=True,
            breakpoint=checkpoint is not None, checkpoint=checkpoint, validate_page=validate,
            max_offset=100000, resume_identity=destination, **params, **filters)

    query = pager()
    # Only the audited historical main-business range has a known partition
    # strategy. Future overflows, including individual slices, must surface.
    if table == 'mainbz' and 20021231 <= period <= 20241231 and period % 10000 == 1231:
        tail = query.probe(100000)
        if not tail.empty:
            parts = []
            for kind in ('P', 'D', 'I', 'S'):
                part = pager(type=kind).fetch()
                if ('bz_code' not in part or not part.bz_code.eq(kind).fillna(False).all()
                        or not part.columns.equals(tail.columns)):
                    raise ValueError(f'mainbz/{period}: invalid type={kind} partition')
                if not part.empty:
                    parts.append(part)
            if not parts:
                raise ValueError(f'mainbz/{period}: missing type partitions')
            frame = pd.concat(parts, ignore_index=True)
            # Check the accessible unfiltered prefix, including its last legal
            # page. Compare multiplicities, since item descriptions can repeat.
            # The API infers integer vs float separately in each response.
            numeric = set(frame.select_dtypes(include='number').columns)
            numeric.update({'bz_sales', 'bz_profit', 'bz_cost'}.intersection(frame.columns))

            def counts(data):
                normalized = data.assign(**{key: pd.to_numeric(data[key]).astype('float64') for key in numeric})
                return pd.util.hash_pandas_object(normalized, index=False).value_counts()

            available = counts(frame)
            offset = 0
            while offset <= 100000:
                sample = tail if offset == 100000 else query.probe(offset)
                size = min(len(sample), 100000 - offset) if offset < 100000 else len(sample)
                if not size:
                    raise ValueError(f'mainbz/{period}: missing prefix at offset={offset}')
                observed = counts(sample.iloc[:size])
                available = available.subtract(observed, fill_value=0)
                if available.lt(0).any():
                    raise ValueError(f'mainbz/{period}: unaccounted records at offset={offset}, check type partitions')
                offset += size
        else:
            frame = query.fetch()
    else:
        frame = query.fetch()
    if frame.empty:
        return frame
    required = set(_CORE.get(table, ()))
    if table in _CORE:
        required.update(('ann_date', 'update_flag'))
        if table != 'indicator':
            required.update(('f_ann_date', 'report_type'))
    if missing := required.difference(frame.columns):
        raise ValueError(f'{table}/{period}: missing fields {sorted(missing)}')
    return TS.code_to_secid(frame, drop_old=False)


def _coverage(table: str, frame: pd.DataFrame, baseline: pd.DataFrame) -> tuple[list[str], list[str]]:
    issues: list[str] = []
    diagnostics: list[str] = []
    if table not in _CORE or frame.empty:
        return issues, diagnostics

    def counts(data: pd.DataFrame) -> dict[str, int]:
        result = {field: data['secid'].where(data[field].notna()).nunique()
                  for field in _CORE[table] if field in data}
        if 'update_flag' in data:
            flags = pd.to_numeric(data.update_flag, errors='coerce')
            result['update_flag'] = data.loc[flags.notna(), 'secid'].nunique()
            result['update_flag=1'] = data.loc[flags.eq(1), 'secid'].nunique()
        return result

    stocks = frame.secid.nunique()
    previous = counts(baseline)
    for field, n in counts(frame).items():
        old = previous.get(field, 0)
        detail = f'{field} {n}/{stocks} (previous {old})'
        sparse = field in ('free_cashflow', 'fcff', 'fcfe', 'update_flag=1')
        if n < old * .9 or (not sparse and stocks >= 100 and n < stocks * .1):
            issues.append(detail)
        elif sparse:
            diagnostics.append(detail)
    return issues, diagnostics


def coverage_issues(table: str, frame: pd.DataFrame, baseline: pd.DataFrame) -> list[str]:
    """Return actionable drops and low required-field availability."""
    return _coverage(table, frame, baseline)[0]


def publish_period(table: str, period: int, frame: pd.DataFrame, *, expected: os.stat_result | None = None,
                   expect_absent: bool = False) -> bool:
    """Record a complete verified snapshot under the partition publication lock."""
    path = DB.DBPath('financial', table).path_exact(period)
    label = f'financial/{table}/{period}'
    with output_lock(path):
        if expect_absent and path.exists():
            return False
        if expected is not None:
            if not path.exists():
                return False
            actual = path.stat()
            if (actual.st_ino, actual.st_mtime_ns) != (expected.st_ino, expected.st_mtime_ns):
                return False
        stored = Load.df(path, key_column=None) if path.exists() else pd.DataFrame()
        old = observed_rows(stored)
        if table == 'indicator' and not frame.empty and indicator_import_pending(period):
            downloaded = pd.Timestamp.now(tz='UTC')
            delta = vendor_delta(old, frame)
            receipt = preserve_change(table, period, old, frame, source='pending', cutoff=CALENDAR.today(),
                                      downloaded_at=downloaded, delta=delta)
            report_revision(receipt, table, old, frame, status='pending', history=stored, delta=delta)
            raise IndicatorImportPending(f'{label}: archived pending the pinned indicator import')
        if frame.empty:
            if not old.empty or expected is not None or (table in _CORE and period <= CALENDAR.today(-120)):
                raise ValueError(f'{label}: empty response, preserving stored period')
            record_download(table, period, path, frame)
            return False
        invalid = invalid_filing_dates(table, frame)
        if table in _CORE:
            announced = 'ann_date' if table == 'indicator' else 'f_ann_date'
            stamps = pd.to_datetime(frame[announced].astype('string'), format='%Y%m%d', errors='coerce')
            if not stamps.notna().any():
                raise ValueError(f'{label}: no usable {announced}')
        issues, diagnostics = _coverage(table, frame, old)
        if diagnostics:
            Logger.info(f'{label} vendor statistics: {", ".join(diagnostics)}')
        if table in _CORE and period <= CALENDAR.today(-120):
            desc = DB.load('information', 'description')
            if not desc.empty:
                pool = set(desc.loc[desc.list_dt.le(period) & desc.delist_dt.gt(period), 'secid'])
                missing = pool.difference(frame.secid)
                if missing:
                    delisted = set(desc.loc[desc.delist_dt.le(CALENDAR.today()), 'secid'])
                    active = missing - delisted
                    detail = (f'missing {len(missing)}/{len(pool)} listed, {len(missing & delisted)} since delisted, '
                              f'{len(active)} still active: {sorted(active)[:10]}')
                    if len(active) > max(5, len(pool) * .005):
                        issues.append(detail)
                    else:
                        Logger.info(f'{label} coverage: {detail}')
        if not old.empty and len(frame) < .9 * len(old):
            issues.append(f'vendor rows decreased {len(old)} -> {len(frame)}')
        if issues:
            Logger.warning(f'{label} coverage: {", ".join(issues)}')
        downloaded = pd.Timestamp.now(tz='UTC')
        started = perf_counter()
        outcome = record_snapshot(table, stored, frame, downloaded, financial_issuer_aliases())
        if outcome is None:
            record_download(table, period, path, frame)
            Logger.info(f'{label} unchanged, comparison took {perf_counter() - started:.2f}s')
            return True
        receipt = None
        fresh = frame.drop(columns=LEGACY_ROW, errors='ignore')
        delta = outcome.delta
        compared = perf_counter()
        if table in _CORE and (outcome.added or outcome.disappeared):
            delta = delta or vendor_delta(old, fresh)
            receipt = preserve_change(table, period, old, fresh, source='versions', cutoff=CALENDAR.today(),
                                      downloaded_at=downloaded, delta=delta)
        archived = perf_counter()
        if not DB.save(outcome.rows, 'financial', table, date=period):
            raise OSError(f'{label}: publication failed')
        published = perf_counter()
        record_pit_change(table, period, old, fresh, published=outcome.rows, delta=delta)
        report_revision(receipt, table, old, fresh, status='published', history=stored, delta=delta)
        Logger.info(f'{label} comparison {compared - started:.2f}s, archive {archived - compared:.2f}s, '
                    f'publication {published - archived:.2f}s, review staging {perf_counter() - published:.2f}s')
        if invalid.any():
            axis = 'ann_date' if table == 'indicator' else 'f_ann_date'
            sample = frame.loc[invalid, ['secid', axis]].head(5).values.tolist()
            Logger.warning(f'Financial vendor dates {table}/{period}: {int(invalid.sum())} invalid or before period, '
                           f'sample={sample}, versions={path}')
        if outcome.held:
            Logger.warning(f'Financial vendor disappearance {table}/{period}: {outcome.held} held for review, '
                           f'versions={path}')
        record_download(table, period, path, frame)
        Logger.stdout(f'{label}: {len(frame)} observed rows, {outcome.added} new versions, '
                      f'{outcome.disappeared} disappeared, {frame.secid.nunique()} securities', vb_level=0)
        return True
