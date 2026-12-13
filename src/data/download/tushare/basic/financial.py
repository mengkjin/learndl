"""Read complete Tushare report periods and audit them before atomic publication."""
from __future__ import annotations

from collections.abc import Callable
import os

import pandas as pd

from src.proj import CALENDAR, DB, Logger
from src.proj.db import Load
from src.proj.db.io.output_lock import output_lock

from .core import TS
from .fetcher import TushareIterateFetcher

__all__ = ['APIS', 'fetch_period', 'publish_period', 'coverage_issues', 'fcfe_ready']

APIS = {
    'indicator': 'fina_indicator_vip', 'income': 'income_vip',
    'balance': 'balancesheet_vip', 'cashflow': 'cashflow_vip',
    'forecast': 'forecast_vip', 'express': 'express_vip', 'dividend': 'dividend',
    'mainbz': 'fina_mainbz_vip', 'disclosure': 'disclosure_date',
}
_CORE = {
    'cashflow': ('n_cashflow_act', 'free_cashflow'),
    'indicator': ('eps', 'fcff', 'fcfe'),
    'income': ('n_income_attr_p', 'revenue', 'rd_exp'),
    'balance': ('total_assets', 'total_liab'),
}
_BY_END = {'dividend', 'disclosure'}
_RETAINED = '_retained_disclosure'


def fetch_period(table: str, period: int, request: Callable[..., pd.DataFrame], *,
                 checkpoint: Callable[[], None] | None = None, limit: int | None = None,
                 expected: os.stat_result | None = None) -> pd.DataFrame:
    """Overlap by one row to verify offsets, including after a short/capped page."""
    if limit is None:
        limit = 10000 if table == 'mainbz' else 2000
    if period % 10000 not in (331, 630, 930, 1231) or limit < 2:
        raise ValueError(f'Invalid report period or page size: {period}, {limit}')
    params = {'end_date' if table in _BY_END else 'period': str(period)}
    destination = ('absent' if expected is None else
                   f'{expected.st_dev}:{expected.st_ino}:{expected.st_mtime_ns}:{expected.st_size}')

    def validate(page: pd.DataFrame):
        if ('ts_code' not in page or 'end_date' not in page or page.ts_code.isna().any()
                or not pd.to_numeric(page.end_date, errors='coerce').fillna(-1).eq(period).all()):
            raise ValueError(f'{table}/{period}: wrong report period or missing ticker')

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


def coverage_issues(table: str, frame: pd.DataFrame, baseline: pd.DataFrame) -> list[str]:
    """Report availability independently for each field and for newer filing versions."""
    issues = []
    if table not in _CORE or frame.empty:
        return issues
    stocks = frame.secid.nunique()
    for field in (*_CORE[table], 'update_flag'):
        def count(data):
            present = data[field].astype(str).eq('1') if field == 'update_flag' else data[field].notna()
            return data.loc[present, 'secid'].nunique()

        n = count(frame)
        old = count(baseline) if field in baseline else 0
        if n < old * .9 or (stocks >= 100 and n < stocks * .1):
            issues.append(f'{field}={n}/{stocks} (previous {old})')
    return issues


def fcfe_ready(frame: pd.DataFrame, period: int = 20260930) -> bool:
    """Count valid latest observations against all issuers listed at period end."""
    if frame.empty or not {'fcfe', 'secid', 'ann_date', 'update_flag'}.issubset(frame):
        return False
    if _RETAINED in frame:
        frame = frame.loc[~frame[_RETAINED].astype('boolean').fillna(False)]
    visible = frame.loc[frame.secid.ge(0) & frame.ann_date.notna()]
    latest = visible.loc[visible.ann_date.eq(visible.groupby('secid').ann_date.transform('max'))]
    flags = pd.to_numeric(latest.update_flag, errors='coerce').fillna(-1)
    latest = latest.loc[flags.eq(flags.groupby(latest.secid).transform('max'))]
    valid = latest.groupby('secid').fcfe.nunique(dropna=False).eq(1) & latest.groupby('secid').fcfe.count().gt(0)
    description = DB.load('information', 'description')
    if description.empty:
        return False
    pool = description.loc[description.list_dt.le(period) & description.delist_dt.gt(period), 'secid'].unique()
    return bool(len(pool) and valid.reindex(pool, fill_value=False).mean() >= .8)


def publish_period(table: str, period: int, frame: pd.DataFrame, *, expected: os.stat_result | None = None,
                   expect_absent: bool = False) -> bool:
    """Publish only a verified current snapshot. Provider revisions are informational."""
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
        old = Load.df(path, key_column=None) if path.exists() else pd.DataFrame()
        if frame.empty:
            if not old.empty or expected is not None or (table in _CORE and period <= CALENDAR.today(-120)):
                raise ValueError(f'{label}: empty response, preserving stored period')
            return False
        if table in _CORE:
            announced = 'ann_date' if table == 'indicator' else 'f_ann_date'
            if not frame[announced].notna().any():
                raise ValueError(f'{label}: no usable {announced}')
        issues = coverage_issues(table, frame, old)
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
        if old.equals(frame):
            return True
        if not DB.save(frame, 'financial', table, date=period):
            raise OSError(f'{label}: publication failed')
        Logger.stdout(f'{label}: {len(frame)} rows, {frame.secid.nunique()} securities', vb_level=0)
        return True
