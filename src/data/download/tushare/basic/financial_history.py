"""Keep source evidence outside PIT inputs and rotate historical vendor comparisons."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from shutil import rmtree
from time import perf_counter, time_ns
from typing import TypedDict
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
from pyarrow import feather

from src.data.loader.financial_versions import exclude_vendor_versions, source_row_digest
from src.proj import CALENDAR, DB, Logger, MACHINE, PATH, Proj
from src.proj.db import Load, Save
from src.proj.db.io.dataframe import dfIOHandler
from src.proj.db.io.output_lock import output_lock
from src.proj.db.io.table_schema import frame_to_arrow
from src.proj.db.io.vendor_versions import AVAILABLE_FROM, REPLACED_FROM, observed_rows
from src.shared.file_ops import atomic_bytes, atomic_json

from .financial_candidates import candidate_changes
from .financial_store import VendorDelta, vendor_delta, vendor_row_hashes as row_hashes

__all__ = ['audit_period', 'preserve_change', 'row_hashes', 'snapshot_identity',
           'daily_revision_report', 'report_revision', 'indicator_import_pending', 'indicator_import_receipts',
           'IndicatorImportPending', 'record_pit_change']


@dataclass
class _DailyRevisions:
    day: int
    unstaged: dict[Path, Callable[[], None]] = field(default_factory=dict)
    scan: Callable[[int, dict[tuple[str, int], set[int]]], tuple[bytes | None, bool]] | None = None


_REVISIONS: ContextVar[_DailyRevisions | None] = ContextVar('financial_daily_revisions', default=None)
_INDICATOR_IMPORT = frozenset((20231231, 20241231, 20250331, 20250630, 20250930, 20251231))


class _RevisionGroup(TypedDict):
    key: list[str]
    fields: list[str]
    before_dates: list[str]
    after_dates: list[str]
    before_rows: int
    after_rows: int
    change: str
    excluded: list[str]


class _MailHandoff(TypedDict):
    notification_id: str
    digest: str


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


@contextmanager
def daily_revision_report(day: int, *, notification_id: str | None = None,
                          retained: Callable[[str, str], bool] | None = None,
                          scan: Callable[[int, dict[tuple[str, int], set[int]]], tuple[bytes | None, bool]] | None = None):
    """Attach one non-first disclosure package to the existing daily result."""
    report = _DailyRevisions(day, scan=scan)
    token = _REVISIONS.set(report)
    try:
        yield
    finally:
        _REVISIONS.reset(token)
        for receipt, stage in report.unstaged.items():
            try:
                stage()
            except Exception as exc:
                Logger.conclude(
                    f'Financial revision requires manual attachment recovery from {receipt}: '
                    f'no queue copy could be retained ({type(exc).__name__}: {exc})', level='error',
                )
        started = perf_counter()
        try:
            _attach_revisions(day, notification_id, retained)
        except Exception as exc:
            Logger.warning(f'Financial revision attachment deferred for {day}: {type(exc).__name__}: {exc}')
        Logger.info(f'Financial revision processing for {day} took {perf_counter() - started:.2f}s')
        if scan is not None:
            try:
                _attach_pit(day, notification_id, retained, scan)
            except Exception as exc:
                Logger.warning(f'Daily PIT scan deferred for {day}: {type(exc).__name__}: {exc}')


def record_pit_change(table: str, period: int, before: pd.DataFrame, after: pd.DataFrame, *,
                      published: pd.DataFrame | None = None, delta: VendorDelta | None = None) -> None:
    """Retain changed issuers until the daily PIT attachment is durable, including first-day ties."""
    report = _REVISIONS.get()
    if report is None or report.scan is None or table not in (
            'income', 'cashflow', 'balance', 'indicator', 'disclosure', 'express', 'forecast'):
        return
    try:
        delta = delta or vendor_delta(before, after)
        codes = sorted({int(code) for rows in (delta.removed, delta.added) if not rows.empty for code in rows.secid.dropna()
                        if int(code) >= 0})
        if not codes:
            return
        # Keep later acquisition and replacement boundaries even when the next download is identical.
        schedule: dict[int, set[int]] = {report.day: set(codes)}
        if published is not None:
            rows = published.loc[published.secid.isin(codes)]
            axis = {'disclosure': 'actual_date', 'income': 'f_ann_date', 'balance': 'f_ann_date',
                    'cashflow': 'f_ann_date'}.get(table, 'ann_date')
            for column in (axis, AVAILABLE_FROM, REPLACED_FROM):
                if column not in rows:
                    continue
                dates = pd.to_numeric(rows[column], errors='coerce')
                for index, day in dates.loc[dates.gt(report.day)].items():
                    if pd.notna(pd.to_datetime(str(int(day)), format='%Y%m%d', errors='coerce')):
                        schedule.setdefault(int(day), set()).add(int(str(rows.at[index, 'secid'])))
        for due, affected in schedule.items():
            body = json.dumps([table, period, sorted(affected), due]).encode()
            atomic_bytes(_root() / 'daily-pit' / 'pending' / f'{time_ns()}-{sha256(body).hexdigest()}.json', body)
    except Exception as exc:
        Logger.conclude(f'Daily PIT change could not be queued for {table}/{period}: {exc}', level='error')


def _attach_pit(day: int, notification_id: str | None, retained: Callable[[str, str], bool] | None,
                scan: Callable[[int, dict[tuple[str, int], set[int]]], tuple[bytes | None, bool]]) -> None:
    root = _root() / 'daily-pit'
    pending = root / 'pending'
    idle = f'Daily PIT {day} | no changes due for review'
    if not pending.is_dir():
        Logger.info(idle)
        return
    with output_lock(pending):
        tasks: dict[tuple[str, int], set[int]] = {}
        ready: list[Path] = []
        checked: dict[tuple[str, str], bool] = {}
        for file in sorted(pending.glob('*.json')):
            handoff = root / 'mail-handoffs' / file.name
            if not _needs_revision((pending,), file.name, handoff, retained, checked):
                continue
            table, period, codes, observed = json.loads(file.read_bytes())
            if observed <= day:
                tasks.setdefault((table, period), set()).update(codes)
                ready.append(file)
        if not tasks:
            Logger.info(idle)
            return
        started = perf_counter()
        payload, complete = scan(day, tasks)
        Logger.info(f'Daily PIT scan for {day} took {perf_counter() - started:.2f}s')
        if payload is None:
            if complete:
                for file in ready:
                    file.unlink(missing_ok=True)
            return
        attachment = root / str(day) / f'financial-pit-{time_ns()}.json.gz'
        atomic_bytes(attachment, payload, replace=False)
        if complete and notification_id:
            record = _MailHandoff(notification_id=notification_id, digest=sha256(payload).hexdigest())
            for file in ready:
                atomic_json(root / 'mail-handoffs' / file.name, record)
        Proj.email_attachments.append(attachment, filename=f'financial-pit-{day}.json.gz')


def _queue_directories(root: Path) -> tuple[Path, ...]:
    return root / 'pending', root / 'pending-fallback', root.parent / 'report-evidence'


def _remove_revision(directories: tuple[Path, ...], name: str) -> bool:
    remaining = False
    primary, *recoveries = (directory / name for directory in directories)
    for pending, remove in ((primary, Path.unlink), *((path, rmtree) for path in recoveries)):
        try:
            remove(pending)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError as exc:
            remaining = True
            Logger.warning(f'Financial revision cleanup pending {pending}: {exc}')
    return not remaining


def _attach_revisions(day: int, notification_id: str | None,
                      retained: Callable[[str, str], bool] | None) -> None:
    root = _root() / 'daily'
    directories = _queue_directories(root)
    if not root.is_dir() and not directories[-1].is_dir():
        return
    with output_lock(root / 'pending'):
        candidates: dict[str, Path] = {}
        for directory in directories:
            try:
                for pending in directory.iterdir():
                    if (pending.suffix == '.zip'
                            and (directory == directories[0] or (pending / 'receipt.json').is_file())):
                        candidates.setdefault(pending.name, pending)
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError as exc:
                Logger.warning(f'Financial revision queue unreadable {directory}: {exc}')
        buffer = BytesIO()
        manifest = []
        ready: list[Path] = []
        checked: dict[tuple[str, str], bool] = {}
        with ZipFile(buffer, 'w', ZIP_DEFLATED) as bundle:
            for name, pending in sorted(candidates.items()):
                handoff = root / 'mail-handoffs' / f'{pending.stem}.json'
                if not _needs_revision(directories, name, handoff, retained, checked):
                    continue
                try:
                    meta, before, after, known = _read_revision(pending)
                    if meta['report_day'] > day:
                        continue
                    details = _revision_details(meta['table'], meta['period'], before, after, known,
                                                meta.pop('changed_keys', None))
                    if details is None:
                        _remove_revision(directories, name)
                        continue
                    previous, current, groups = details
                    previous_bytes = _feather_bytes(previous.reset_index(drop=True))
                    current_bytes = _feather_bytes(current.reset_index(drop=True))
                except Exception as exc:
                    Logger.warning(f'Financial revision still pending {pending}: {type(exc).__name__}: {exc}')
                    continue
                ready.append(handoff)
                prefix = f'{len(manifest) + 1:03d}'
                bundle.writestr(f'{prefix}-before.feather', previous_bytes)
                bundle.writestr(f'{prefix}-after.feather', current_bytes)
                manifest.append(dict(meta, entry=prefix, groups=groups))
            bundle.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False))
        if manifest:
            attachment = root / str(day) / f'financial-revisions-{time_ns()}.zip'
            payload = buffer.getvalue()
            atomic_bytes(attachment, payload, replace=False)
            if notification_id is not None:
                record = _MailHandoff(notification_id=notification_id, digest=sha256(payload).hexdigest())
                for handoff in ready:
                    atomic_json(handoff, record)
            Proj.email_attachments.append(attachment, filename=f'financial-revisions-{day}.zip')
            Logger.info(f'Financial revisions attached for {day}: {len(manifest)} snapshots')


def _needs_revision(directories: tuple[Path, ...], name: str, handoff: Path,
                    retained: Callable[[str, str], bool] | None, checked: dict[tuple[str, str], bool]) -> bool:
    try:
        with handoff.open() as stream:
            record: _MailHandoff = json.load(stream)
    except FileNotFoundError:
        return True
    except (OSError, ValueError) as exc:
        Logger.warning(f'Financial revision mail handoff unreadable {handoff}: {exc}')
        return False
    if retained is None:
        return False
    try:
        key = (record['notification_id'], record['digest'])
        if not all(isinstance(value, str) and value for value in key):
            raise ValueError('Invalid financial revision mail handoff fields')
        if key not in checked:
            checked[key] = retained(*key)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        Logger.warning(f'Financial revision mail receipt unreadable {handoff}: {exc}')
        return False
    if not checked[key]:
        return True
    if _remove_revision(directories, name):
        try:
            handoff.unlink(missing_ok=True)
        except OSError as exc:
            Logger.warning(f'Financial revision mail handoff cleanup pending {handoff}: {exc}')
    return False


def _feather_bytes(rows: pd.DataFrame) -> bytes:
    buffer = BytesIO()
    dfIOHandler.save_df(rows, buffer)
    return buffer.getvalue()


def _read_revision(path: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if path.is_dir():
        with (path / 'receipt.json').open() as receipt:
            meta = json.load(receipt)
        return (meta, pd.read_feather(path / 'before.feather'), pd.read_feather(path / 'after.feather'),
                pd.read_feather(path / 'known.feather'))
    with ZipFile(path) as source:
        return (json.loads(source.read('receipt.json')), pd.read_feather(BytesIO(source.read('before.feather'))),
                pd.read_feather(BytesIO(source.read('after.feather'))), pd.read_feather(BytesIO(source.read('known.feather'))))


def _revision_keys(before: pd.DataFrame, after: pd.DataFrame) -> list[str]:
    return ['secid', 'report_type'] if 'report_type' in before and 'report_type' in after else ['secid']


def _identities(rows: pd.DataFrame, keys: list[str]) -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(rows.reindex(columns=keys).astype('string').fillna(''))


def _changed_keys(delta: VendorDelta, keys: list[str]) -> pd.MultiIndex:
    return _identities(delta.removed, keys).unique().union(_identities(delta.added, keys).unique())


def report_revision(receipt: Path | None, table: str, before: pd.DataFrame, after: pd.DataFrame, *,
                    status: str, history: pd.DataFrame | None = None, delta: VendorDelta | None = None) -> None:
    """Stage the source snapshots independently of financial publication and email rendering."""
    if receipt is None or (report := _REVISIONS.get()) is None:
        return
    name = f'{receipt.stem}-{sha256(str(receipt).encode()).hexdigest()}.zip'
    root = _root() / 'daily'
    pending, *recoveries = (directory / name for directory in _queue_directories(root))
    day = report.day

    def stage() -> None:
        with suppress(OSError):
            if pending.is_file():
                return
        for recovery in recoveries:
            with suppress(OSError):
                if (recovery / 'receipt.json').is_file():
                    return
        meta = dict(PATH.read_json(receipt), table=table, status=status, receipt=str(receipt), report_day=day)
        keys = _revision_keys(before, after)
        known = (before if history is None else history).reindex(columns=keys)
        previous, latest = before, after
        if delta is not None:
            # Keep complete peer groups for retries, including disappeared and reappearing securities.
            # Older queued snapshots omit changed_keys and are still compared at attachment time.
            try:
                previous, latest = delta.affected(before, after)
                meta['changed_keys'] = _changed_keys(delta, keys).tolist()
            except Exception as exc:
                previous, latest = before, after
                Logger.warning(f'Financial revision key selection failed for {receipt}, '
                               f'retaining full snapshots: {type(exc).__name__}')
        # These are selections from explicitly keyed vendor tables. Their pandas
        # row labels identify positions in the unfiltered inputs only.
        frames = (('before.feather', previous.reset_index(drop=True)),
                  ('after.feather', latest.reset_index(drop=True)),
                  ('known.feather', known.drop_duplicates(ignore_index=True)))
        buffer = BytesIO()
        try:
            with ZipFile(buffer, 'w', ZIP_DEFLATED) as bundle:
                bundle.writestr('receipt.json', json.dumps(meta, ensure_ascii=False))
                for label, rows in frames:
                    with bundle.open(label, 'w') as entry:
                        feather.write_feather(frame_to_arrow(rows), entry)
            atomic_bytes(pending, buffer.getvalue(), replace=False)
            return
        except FileExistsError:
            with suppress(OSError):
                if pending.is_file():
                    return
        except Exception as exc:
            Logger.warning(f'Financial revision primary queue unavailable for {receipt}: {type(exc).__name__}: {exc}')
        for recovery in recoveries:
            try:
                with output_lock(recovery / 'receipt.json'):
                    for label, rows in frames:
                        if not Save.df(rows, recovery / label, empty_ok=True, vb_level='never'):
                            raise OSError(f'Could not retain financial revision input {recovery / label}')
                    atomic_json(recovery / 'receipt.json', meta)
                return
            except Exception as exc:
                Logger.warning(f'Financial revision recovery storage unavailable {recovery}: {exc}')
        raise OSError(f'No financial revision storage available for {receipt}')

    try:
        stage()
        report.unstaged.pop(receipt, None)
    except Exception as exc:
        report.unstaged[receipt] = stage
        Logger.warning(f'Financial revision queue write deferred for {receipt}: {type(exc).__name__}: {exc}')


def _revision_details(table: str, period: int, before: pd.DataFrame, after: pd.DataFrame,
                      known: pd.DataFrame, changed_keys: list[list[str]] | None = None
                      ) -> tuple[pd.DataFrame, pd.DataFrame, list[_RevisionGroup]] | None:
    keys = _revision_keys(before, after)
    # Identify affected groups without reducing the candidate rows in each group.
    if changed_keys is None:
        changed = _changed_keys(vendor_delta(before, after), keys)
    else:
        changed = pd.MultiIndex.from_tuples([tuple(key) for key in changed_keys], names=keys)
    changed = changed.intersection(_identities(known, keys).unique())
    if changed.empty:
        return None
    left = before.loc[_identities(before, keys).isin(changed)]
    right = after.loc[_identities(after, keys).isin(changed)]
    left_keys, right_keys = _identities(left, keys), _identities(right, keys)
    axis = 'ann_date' if table == 'indicator' else 'f_ann_date'
    summary: list[_RevisionGroup] = []
    for key in changed:
        prior = left.loc[left_keys.isin([key])]
        current = right.loc[right_keys.isin([key])]
        admitted = exclude_vendor_versions(current, table, period)
        blocked = current.loc[~current.index.isin(admitted.index)]
        fields = sorted(str(name) for name in set(prior).union(current)
                        if set(prior.get(name, pd.Series(dtype=object)).astype(str))
                        != set(current.get(name, pd.Series(dtype=object)).astype(str)))
        kind = 'reappeared' if prior.empty else 'disappeared' if current.empty else 'changed'
        summary.append(_RevisionGroup(
            key=list(key), fields=fields,
            before_dates=sorted(set(prior.get(axis, pd.Series(dtype=object)).dropna().astype(str))),
            after_dates=sorted(set(current.get(axis, pd.Series(dtype=object)).dropna().astype(str))),
            before_rows=len(prior), after_rows=len(current), change=kind,
            excluded=[source_row_digest(row) for row in blocked.to_dict('records')],
        ))
    return left, right, summary


def preserve_change(table: str, period: int, stored: pd.DataFrame, fetched: pd.DataFrame, *,
                    source: str, cutoff: int, event_days: tuple[int, ...] = (),
                    downloaded_at: pd.Timestamp | None = None, delta: VendorDelta | None = None) -> Path | None:
    """Capture removed and added vendor rows. These files are never loader inputs."""
    delta = delta or vendor_delta(stored, fetched)
    removed, added = delta.removed, delta.added
    if removed.empty and added.empty:
        return None
    changes, prior, current = candidate_changes(table, *delta.affected(stored, fetched))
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
                delta = vendor_delta(old, fresh)
                receipt = preserve_change(table, period, old, fresh, source='audit', cutoff=cutoff,
                                          downloaded_at=downloaded, delta=delta)
                report_revision(receipt, table, old, fresh, status='pending', history=history, delta=delta)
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
