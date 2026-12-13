"""Read complete Tushare report periods and audit them before atomic publication."""
from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
import os
from pathlib import Path

import pandas as pd

from src.proj import CALENDAR, DB, Logger
from src.proj.db import Load
from src.proj.db.io.output_lock import output_lock

from .core import TS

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
                 checkpoint: Callable[[], None] | None = None, limit: int = 2000) -> pd.DataFrame:
    """Overlap by one row to verify offsets, including after a short/capped page."""
    if period % 10000 not in (331, 630, 930, 1231) or limit < 2:
        raise ValueError(f'Invalid report period or page size: {period}, {limit}')
    params = {'end_date' if table in _BY_END else 'period': str(period)}
    pages: list[pd.DataFrame] = []
    seen: set[bytes] = set()
    count = 0
    for _ in range(1000):
        if checkpoint:
            checkpoint()
        offset = max(0, count - 1)
        page = request(**params, offset=offset, limit=limit)
        label = f'{table}/{period} offset={offset}'
        if not isinstance(page, pd.DataFrame) or not page.columns.is_unique or 'ts_code' not in page:
            raise ValueError(f'{label}: invalid page schema')
        if not len(page):
            if pages:
                raise ValueError(f'{label}: missing page boundary')
            return page
        if page.ts_code.isna().any() or 'end_date' not in page or not pd.to_numeric(page.end_date).eq(period).all():
            raise ValueError(f'{label}: wrong report period or missing ticker')
        if pages:
            if not page.columns.equals(pages[0].columns):
                raise ValueError(f'{label}: inconsistent page columns')
            try:
                pd.testing.assert_frame_equal(pages[-1].tail(1).reset_index(drop=True),
                                              page.head(1).reset_index(drop=True),
                                              check_dtype=False, check_exact=True)
            except AssertionError as exc:
                raise ValueError(f'{label}: unstable or ignored offset') from exc
            if len(page) == 1:
                # Verify EOF separately: an interface might have reduced its page limit.
                if checkpoint:
                    checkpoint()
                end = request(**params, offset=count, limit=1)
                if not isinstance(end, pd.DataFrame) or not end.columns.equals(page.columns) or len(end):
                    raise ValueError(f'{label}: unconfirmed end of data')
                break
        fingerprint = sha256(pd.util.hash_pandas_object(page, index=False).to_numpy().tobytes()).digest()
        if fingerprint in seen:
            raise ValueError(f'{label}: repeated page')
        seen.add(fingerprint)
        pages.append(page.iloc[1:] if pages else page)
        count += len(pages[-1])
    else:
        raise ValueError(f'{table}/{period}: too many pages')
    frame = pd.concat(pages, ignore_index=True)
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


def fcfe_ready(frame: pd.DataFrame) -> bool:
    """Exclude archived and superseded versions from the recovery threshold."""
    if frame.empty or not {'fcfe', 'secid', 'ann_date', 'update_flag'}.issubset(frame):
        return False
    if _RETAINED in frame:
        frame = frame.loc[~frame[_RETAINED].astype('boolean').fillna(False)]
    visible = frame.loc[frame.secid.ge(0) & frame.ann_date.notna()]
    latest = visible.loc[visible.ann_date.eq(visible.groupby('secid').ann_date.transform('max'))]
    flags = pd.to_numeric(latest.update_flag, errors='coerce').fillna(-1)
    latest = latest.loc[flags.eq(flags.groupby(latest.secid).transform('max'))]
    valid = latest.groupby('secid').fcfe.nunique(dropna=False).eq(1) & latest.groupby('secid').fcfe.count().gt(0)
    return bool(len(valid) and valid.mean() >= .8)


def _archive(path: Path) -> None:
    # Keep immutable originals outside the DB date glob, including same-day vendor edits.
    digest = sha256(path.read_bytes()).hexdigest()
    target = path.parent / '.filing_history' / path.stem / f'{digest}{path.suffix}'
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        os.link(path, target)


def _preserve_versions(table: str, old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Keep disclosures no longer returned, without mixing superseded same-key snapshots."""
    if old.empty or table not in _CORE:
        return new
    keys = ['secid', 'ann_date', 'update_flag']
    if table != 'indicator':
        keys.extend(['f_ann_date', 'report_type', 'comp_type'])
    keys = [key for key in keys if key in old and key in new]

    def identities(data):
        return pd.MultiIndex.from_frame(data[keys].astype('string'))

    retained = old.loc[~identities(old).isin(identities(new))].copy()
    if retained.empty:
        return new
    for field in ('ts_code', 'end_date', 'ann_date', 'f_ann_date', 'report_type', 'comp_type', 'end_type', 'update_flag'):
        if field in retained and field in new:
            retained[field] = retained[field].astype('string')
            new[field] = new[field].astype('string')
    # Publish provenance atomically with the rows. A subsequent retry must
    # compare the vendor page count only with the preceding vendor snapshot.
    retained[_RETAINED] = True
    return pd.concat([new.assign(**{_RETAINED: False}), retained], ignore_index=True)


def publish_period(table: str, period: int, frame: pd.DataFrame, *, expected: os.stat_result | None = None) -> bool:
    """Audit a complete snapshot and retain the original file before replacing it."""
    path = DB.DBPath('financial', table).path_exact(period)
    label = f'financial/{table}/{period}'
    with output_lock(path):
        if expected is not None:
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
            for field in (announced, 'update_flag', _CORE[table][0]):
                if not frame[field].notna().any():
                    raise ValueError(f'{label}: no usable {field}')
        baseline = old.loc[~old[_RETAINED].astype('boolean').fillna(False)] if _RETAINED in old else old
        issues = coverage_issues(table, frame, baseline)
        pool = set()
        if table in _CORE and period <= CALENDAR.today(-120):
            desc = DB.load('information', 'description')
            if not desc.empty:
                pool = set(desc.loc[desc.list_dt.le(period) & desc.delist_dt.gt(period), 'secid'])
                missing = pool.difference(frame.secid)
                if len(missing) > max(10, len(pool) * .05):
                    raise ValueError(f'{label}: missing {len(missing)}/{len(pool)} listed companies')
                if missing:
                    issues.append(f'missing {len(missing)}/{len(pool)} listed: {sorted(missing)[:10]}')
        if not baseline.empty:
            lost = set(baseline.secid) - set(frame.secid)
            # Legacy snapshots include retired non-listed identifiers. Keep their
            # rows but assess issuer loss against the period's listed universe.
            previous = set(baseline.secid)
            if pool:
                previous.intersection_update(pool)
            if len(frame) < .9 * len(baseline) or len(lost & previous) > .05 * len(previous):
                raise ValueError(f'{label}: coverage regression {len(baseline)} -> {len(frame)}, '
                                 f'{len(lost)} lost securities, retaining original')
            if lost:
                issues.append(f'{len(lost)} missing prior securities')
            if table in _CORE:
                for field in _CORE[table]:
                    if field in baseline and baseline[field].count() and not frame[field].count():
                        raise ValueError(f'{label}: {field} disappeared, retaining original')
        if issues:
            Logger.warning(f'{label} coverage: {", ".join(issues)}')
        result = _preserve_versions(table, old, frame)
        if old.equals(result):
            return True
        if path.exists():
            _archive(path)
        if not DB.save(result, 'financial', table, date=period):
            raise OSError(f'{label}: publication failed')
        Logger.stdout(f'{label}: {len(frame)} rows, {frame.secid.nunique()} securities, '
                      f'{len(result)-len(frame)} historical versions retained', vb_level=0)
        return True
