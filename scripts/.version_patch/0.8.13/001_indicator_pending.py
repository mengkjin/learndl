# coding: utf-8
# author: Learndl
# date: 2026-12-27
# description: Admit the six pinned indicator deltas before reviewed replay.
# content: Retain old rows and back up every changed Feather.
# email: False
# mode: os
"""Reconcile verified archived indicator deltas without requesting fresh vendor data."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd

from src.data.download.tushare.basic.financial_history import row_hashes
from src.data.download.tushare.basic.financial_store import financial_issuer_aliases, invalid_filing_dates, record_snapshot
from src.data.loader.financial_versions import exclude_vendor_versions, source_row_digest
from src.ops.version_patch import Context, load_patch_support
from src.proj import DB, Logger, MACHINE, PATH
from src.proj.db.io.output_lock import output_lock
from src.proj.db.io.vendor_versions import AVAILABLE_FROM, DOWNLOADED_AT, OBSERVED_UNTIL, REPLACED_FROM, observed_rows
from src.shared.file_ops import atomic_bytes, atomic_json

__all__ = ['apply', 'verify']


def _sources(ctx: Context):
    manifest = load_patch_support('0.8.13', 'indicator_pending', root=ctx.root).EVIDENCE
    root = PATH.lc_machine / 'financial_disclosures' / 'pending' / 'indicator'
    for period, (relative, hashes) in manifest.items():
        receipt_path = root / relative
        for name, expected in hashes.items():
            path = receipt_path.with_name(name)
            if sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f'Indicator evidence checksum changed: {path}')
        receipt = PATH.read_json(receipt_path)
        before = pd.read_feather(receipt_path.with_name('before.feather'))
        after = pd.read_feather(receipt_path.with_name('after.feather'))
        if (receipt['table'] != 'indicator' or receipt['period'] != period or receipt['source'] != 'pending'
                or len(before) != receipt['removed'] or len(after) != receipt['added']
                or set(before) != set(after)):
            raise ValueError(f'Invalid indicator evidence coverage: {receipt_path}')
        through = pd.Timestamp(int(receipt_path.stem.rsplit('-', 1)[1]), unit='ns', tz='UTC')
        yield period, receipt_path, through, before, after


def _multiset(rows: pd.DataFrame, columns: pd.Index) -> Counter:
    return Counter(row_hashes(rows.reindex(columns=columns)))


def _prepare(period: int, through: pd.Timestamp, raw: pd.DataFrame, before: pd.DataFrame, after: pd.DataFrame):
    current = observed_rows(raw)
    if set(current) != set(before):
        raise ValueError(f'Indicator {period}: partition schema differs from archived evidence')
    columns = current.columns
    prior, fresh = _multiset(before, columns), _multiset(after, columns)
    counts = _multiset(current, columns)
    local_day = int((through.tz_convert('Asia/Shanghai').date() + pd.Timedelta(days=1)).strftime('%Y%m%d'))
    if fresh <= counts and not (prior & counts):
        # Resume after an atomic publication. Confirm the retired source rows survived.
        if not prior <= _multiset(raw, columns):
            raise ValueError(f'Indicator {period}: prior versions missing from history')
        active = raw.loc[raw[OBSERVED_UNTIL].isna()]
        imported = active.loc[row_hashes(active[columns]).isin(fresh)]
        if (not imported[AVAILABLE_FROM].eq(local_day).fillna(False).all()
                or imported[DOWNLOADED_AT].notna().any()):
            raise ValueError(f'Indicator {period}: historical acquisition boundary differs')
        return None
    if not prior <= counts or fresh & counts:
        raise ValueError(f'Indicator {period}: current rows differ from the pinned delta')
    remaining = prior.copy()
    drop = []
    for index, digest in row_hashes(current).items():
        if remaining[digest] > 0:
            remaining[digest] -= 1
            drop.append(index)
    updated = pd.concat([current.drop(index=drop), after[columns]], ignore_index=True)
    # Preserve unusable vendor versions as evidence, but require valid dates in this approved delta.
    if invalid_filing_dates('indicator', after, period).any():
        raise ValueError(f'Indicator {period}: new vendor payload has an invalid disclosure day')
    result = record_snapshot('indicator', raw, updated, through, financial_issuer_aliases(), report_period=period)
    if result is None or result.added != len(after) or result.disappeared != len(before):
        raise ValueError(f'Indicator {period}: version merge did not match the approved delta')
    rows = result.rows
    learned = rows.index[-result.added:]
    # Receipt time is an upper bound. Keep actual acquisition unknown and do not
    # infer earlier eligibility for added issuers or same-date replacements.
    rows.loc[learned, AVAILABLE_FROM] = local_day
    rows.loc[learned, DOWNLOADED_AT] = pd.NaT
    # Each pinned replacement has a unique old/new pair for this issuer.
    # Backdated corrections supersede the old release only from the known boundary.
    admitted = exclude_vendor_versions(after, 'indicator', period)
    successors = admitted.loc[admitted.secid.isin(before.secid)]
    predecessors = before.loc[before.secid.isin(successors.secid)]
    if successors.secid.duplicated().any() or predecessors.secid.duplicated().any():
        raise ValueError(f'Indicator {period}: ambiguous archived replacement')
    expiry = successors.set_index('secid').ann_date.astype(int).clip(lower=local_day)
    # record_snapshot preserves original history order ahead of the appended rows.
    missing = rows.loc[rows[OBSERVED_UNTIL].eq(through)].index
    matched = rows.loc[missing, 'secid'].map(expiry)
    rows.loc[matched.dropna().index, REPLACED_FROM] = matched.dropna().astype('int64')
    return rows


def _target() -> bool:
    return MACHINE.name == 'mengkjin-server'


def _receipt(period: int) -> Path:
    return PATH.lc_machine / 'financial_disclosures' / 'imports' / '0.8.13' / f'indicator-{period}.json'


def apply(ctx: Context) -> None:
    """Prepare all six deltas before any partition changes, then publish atomically."""
    Logger.info('Indicator 0.8.13 starting six-period incremental import')
    if not _target():
        Logger.info(f'Indicator 0.8.13 skipped on {MACHINE.name}')
        return
    plans = []
    for period, source, through, before, after in _sources(ctx):
        path = DB.DBPath('financial', 'indicator').path_exact(period)
        with output_lock(path):
            original = path.read_bytes()
            rows = _prepare(period, through, pd.read_feather(BytesIO(original)), before, after)
        received = sorted(source_row_digest(row) for row in after.to_dict('records'))
        plans.append((period, source, through, path, original, rows, received))
        Logger.info(f'Indicator 0.8.13 prepared {len(plans)}/6 {period}')
    for index, (period, source, through, path, original, rows, received) in enumerate(plans, 1):
        with output_lock(path):
            if path.read_bytes() != original:
                raise RuntimeError(f'Indicator {period}: live partition changed during migration')
            if rows is not None:
                atomic_bytes(ctx.backup_dir / path.name, original, replace=False)
                buffer = BytesIO()
                rows.to_feather(buffer)
                atomic_bytes(path, buffer.getvalue())
            knowledge_day = int((through.tz_convert('Asia/Shanghai').date() + pd.Timedelta(days=1)).strftime('%Y%m%d'))
            atomic_json(_receipt(period), dict(source=str(source), receipt_upper_bound=through.isoformat(),
                                               added=len(received), digests=received, knowledge_day=knowledge_day,
                                               partition_sha256=sha256(path.read_bytes()).hexdigest()))
        Logger.info(f'Indicator 0.8.13 published {index}/6 {period}, {len(received)} evidence rows')


def verify(ctx: Context) -> bool:
    """Read back all approved versions and their admission receipts."""
    if not _target():
        return True
    for index, (period, source, through, before, after) in enumerate(_sources(ctx), 1):
        path = DB.DBPath('financial', 'indicator').path_exact(period)
        payload = path.read_bytes()
        receipt = PATH.read_json(_receipt(period))
        if (receipt['source'] != str(source) or receipt['partition_sha256'] != sha256(payload).hexdigest()
                or _prepare(period, through, pd.read_feather(BytesIO(payload)), before, after) is not None):
            raise ValueError(f'Indicator {period}: incremental import readback differs')
        Logger.info(f'Indicator 0.8.13 verified {index}/6 {period}')
    return True
