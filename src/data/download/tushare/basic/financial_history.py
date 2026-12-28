"""Keep source evidence outside PIT inputs and rotate historical vendor comparisons."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import time_ns
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from src.data.loader.financial_versions import exclude_vendor_versions, source_row_digest
from src.proj import CALENDAR, DB, Logger, MACHINE, PATH, Proj
from src.proj.db import Load, Save
from src.proj.db.io.output_lock import output_lock
from src.proj.db.io.vendor_versions import observed_rows
from src.shared.file_ops import atomic_bytes, atomic_json

from .financial_candidates import candidate_changes
from .financial_store import vendor_row_hashes as row_hashes

__all__ = ['audit_period', 'preserve_change', 'row_hashes', 'snapshot_identity',
           'daily_revision_report', 'report_revision', 'indicator_import_pending', 'indicator_import_receipts',
           'IndicatorImportPending']


_REVISIONS: ContextVar[list[tuple[Path, str, bytes, bytes, list[dict]]] | None] = ContextVar(
    'financial_daily_revisions', default=None)
_INDICATOR_IMPORT = frozenset((20231231, 20241231, 20250331, 20250630, 20250930, 20251231))


class IndicatorImportPending(RuntimeError):
    """Keep the disclosure date eligible for retry until the version patch runs."""


def _root() -> Path:
    return PATH.local / MACHINE.name / 'financial_disclosures'


def indicator_import_receipts(period: int | None = None) -> tuple[Path, ...]:
    """Identify the admission receipts required on the existing production host."""
    if MACHINE.name != 'mengkjin-server':
        return ()
    targets = _INDICATOR_IMPORT if period is None else _INDICATOR_IMPORT.intersection((period,))
    return tuple(_root() / 'imports' / '0.8.13' / f'indicator-{day}.json' for day in sorted(targets))


def indicator_import_pending(period: int | None = None) -> bool:
    """Hold the pinned indicator periods until the release patch has admitted them."""
    return any(not receipt.is_file() for receipt in indicator_import_receipts(period))


def snapshot_identity(path: Path) -> tuple[int, int, int, int] | None:
    try:
        state = path.stat()
    except FileNotFoundError:
        return None
    return state.st_dev, state.st_ino, state.st_mtime_ns, state.st_size


def _delta(left: pd.DataFrame, right: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if set(left) != set(right) or left.empty or right.empty:
        return left, right

    def identity(frame: pd.DataFrame):
        hashes = row_hashes(frame)
        return pd.MultiIndex.from_arrays([hashes, hashes.groupby(hashes).cumcount()])

    prior, current = identity(left), identity(right)
    return left.loc[~prior.isin(current)], right.loc[~current.isin(prior)]


@contextmanager
def daily_revision_report(day: int):
    """Attach one non-first disclosure package to the existing daily result."""
    entries: list[tuple[Path, str, bytes, bytes, list[dict]]] = []
    token = _REVISIONS.set(entries)
    try:
        yield
    finally:
        _REVISIONS.reset(token)
        if entries:
            buffer = BytesIO()
            manifest = []
            with ZipFile(buffer, 'w', ZIP_DEFLATED) as bundle:
                for index, (receipt, status, before, after, groups) in enumerate(entries, 1):
                    prefix = f'{index:03d}'
                    bundle.writestr(f'{prefix}-before.feather', before)
                    bundle.writestr(f'{prefix}-after.feather', after)
                    manifest.append(dict(PATH.read_json(receipt), entry=prefix, status=status,
                                         receipt=str(receipt), groups=groups))
                bundle.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False))
            path = _root() / 'daily' / str(day) / f'financial-revisions-{time_ns()}.zip'
            atomic_bytes(path, buffer.getvalue(), replace=False)
            Proj.email_attachments.append(path, filename=f'financial-revisions-{day}.zip')
            Logger.info(f'Financial revisions attached for {day}: {len(entries)} snapshots')


def report_revision(receipt: Path | None, table: str, before: pd.DataFrame, after: pd.DataFrame, *,
                    status: str, history: pd.DataFrame | None = None) -> None:
    """Collect changes for known disclosure groups and keep the complete prior and current rows."""
    if receipt is None or (entries := _REVISIONS.get()) is None:
        return
    removed, added = _delta(before, after)
    keys = ['secid']
    if 'report_type' in before and 'report_type' in after:
        keys.append('report_type')

    def identities(rows: pd.DataFrame):
        return pd.MultiIndex.from_frame(rows.reindex(columns=keys).astype('string').fillna(''))

    known = identities(before if history is None else history)
    changed = identities(removed).union(identities(added)).intersection(known)
    if changed.empty:
        return
    left = before.loc[identities(before).isin(changed)]
    right = after.loc[identities(after).isin(changed)]
    left_keys, right_keys = identities(left), identities(right)
    period = int(PATH.read_json(receipt)['period'])
    axis = 'ann_date' if table == 'indicator' else 'f_ann_date'
    summary = []
    for key in changed.unique():
        prior = left.loc[left_keys.isin([key])]
        current = right.loc[right_keys.isin([key])]
        admitted = exclude_vendor_versions(current, table, period)
        blocked = current.loc[~current.index.isin(admitted.index)]
        fields = sorted(str(name) for name in set(prior).union(current)
                        if set(prior.get(name, pd.Series(dtype=object)).astype(str))
                        != set(current.get(name, pd.Series(dtype=object)).astype(str)))
        kind = 'reappeared' if prior.empty else 'disappeared' if current.empty else 'changed'
        summary.append(dict(key=list(key), fields=fields,
                            before_dates=sorted(set(prior.get(axis, pd.Series(dtype=object)).dropna().astype(str))),
                            after_dates=sorted(set(current.get(axis, pd.Series(dtype=object)).dropna().astype(str))),
                            before_rows=len(prior), after_rows=len(current), change=kind,
                            excluded=[source_row_digest(row) for row in blocked.to_dict('records')]))
    prior_bytes, current_bytes = BytesIO(), BytesIO()
    left.reset_index(drop=True).to_feather(prior_bytes)
    right.reset_index(drop=True).to_feather(current_bytes)
    entries.append((receipt, status, prior_bytes.getvalue(), current_bytes.getvalue(), summary))


def preserve_change(table: str, period: int, stored: pd.DataFrame, fetched: pd.DataFrame, *,
                    source: str, cutoff: int, event_days: tuple[int, ...] = (),
                    downloaded_at: pd.Timestamp | None = None) -> Path | None:
    """Capture removed and added vendor rows. These files are never loader inputs."""
    removed, added = _delta(stored, fetched)
    if removed.empty and added.empty:
        return None
    changes, prior, current = candidate_changes(table, stored, fetched)
    # A new period has no previous revision to preserve. Keep initial ties.
    if source == 'versions' and stored.empty and not changes:
        return None
    evidence = {'before': removed, 'after': added}
    if changes:
        # Row deltas omit unchanged candidates. Archive the two complete sets
        # for these disclosures, including peers shared by the snapshots.
        evidence.update(candidates_before=prior, candidates_after=current)
    digest = sha256()
    for rows in evidence.values():
        digest.update(repr((sorted(map(str, rows.columns)), len(rows))).encode())
        if not rows.empty:
            digest.update(row_hashes(rows).sort_values().to_numpy().tobytes())
    folder = _root() / source / table / str(period) / digest.hexdigest()
    receipt = folder / f'{cutoff}-{time_ns()}.json'
    first_observation = source == 'versions' or not any(folder.glob('*.json'))
    for label, rows in evidence.items():
        path = folder / f'{label}.feather'
        if not rows.empty and not path.exists() and not Save.df(rows.reset_index(drop=True), path):
            raise OSError(f'{table}/{period}: cannot archive {label} rows')
    atomic_json(receipt, dict(table=table, period=period, observed=cutoff, source=source, event_days=event_days,
                              archived_at_utc=pd.Timestamp.now(tz='UTC').isoformat(),
                              downloaded_at_utc=None if downloaded_at is None else downloaded_at.isoformat(),
                              stored=len(stored), fetched=len(fetched), removed=len(removed), added=len(added),
                              candidate_changes=changes,
                              stored_columns=sorted(map(str, stored)), fetched_columns=sorted(map(str, fetched))))
    new = sum(len(change['added']) for change in changes)
    revised = sum(len(change['changed']) for change in changes)
    if first_observation and (new or revised):
        Logger.warning(f'Financial vendor candidates {table}/{period}: {new} new, {revised} changed fields, '
                       f'{len(changes)} affected disclosures, review: {receipt}')
    return receipt


def audit_period(table: str, cutoff: int, fetch: Callable[[int], pd.DataFrame]) -> None:
    """Check one mature quarter per table per cutoff. Never publish silent changes."""
    cursor = _root() / 'audit' / f'{table}.json'
    with output_lock(cursor):
        state = PATH.read_json(cursor) if cursor.exists() else {}
        if state.get('attempted', 0) >= cutoff:
            return
        mature = int(CALENDAR.cd(cutoff, -120))
        periods = {int(p) for p in DB.dates('financial', table)
                   if 19970331 <= p <= mature and p % 10000 in (331, 630, 930, 1231)}
        periods.update(map(int, CALENDAR.qe_within(20050630, mature)))
        if not periods:
            return
        records = state.setdefault('periods', {})
        period = min(periods, key=lambda p: (records.get(str(p), {}).get('attempted', 0), -p))
        state['attempted'] = cutoff
        record = records.setdefault(str(period), {})
        record['attempted'] = cutoff
        try:
            path = DB.DBPath('financial', table).path_exact(period)
            before = snapshot_identity(path)
            fresh = fetch(period)
            downloaded = pd.Timestamp.now(tz='UTC')
            if fresh.empty:
                raise ValueError(f'{table}/{period}: empty historical response')
            with output_lock(path):
                if snapshot_identity(path) != before:
                    raise RuntimeError(f'{table}/{period}: changed during historical comparison')
                history = Load.df(path, key_column=None) if before else pd.DataFrame()
                old = observed_rows(history)
                receipt = preserve_change(table, period, old, fresh, source='audit', cutoff=cutoff,
                                          downloaded_at=downloaded)
                report_revision(receipt, table, old, fresh, status='pending', history=history)
            record.pop('failure', None)
            record.update(checked=cutoff, status='different' if receipt else 'matched',
                          receipt=str(receipt) if receipt else None)
            if receipt:
                Logger.warning(f'Financial history difference {table}/{period}, review required: {receipt}')
            else:
                Logger.info(f'Financial history verified {table}/{period}: {len(fresh)} rows')
        except Exception as exc:
            record.update(status='failed', failure=type(exc).__name__)
            raise
        finally:
            atomic_json(cursor, state)
