"""Read a bounded daily storage summary without scanning the project tree."""
from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from src.proj import Logger
from src.proj.util.filesys.storage_mounts import expected_interim, filesystem_label, linux_mounts
from src.proj.util.filesys.storage_report import format_size

__all__ = ['log_storage_summary']

_BEIJING = ZoneInfo('Asia/Shanghai')
_LOW_FREE = 0.10


@dataclass(frozen=True)
class _Snapshot:
    report: Path
    started: datetime
    finished: datetime
    complete: bool
    errors: int
    permission_errors: int | None
    entries: int
    mount_warning: str
    size: int
    directories: dict[str, int]


def _snapshot(report: Path, root: Path) -> _Snapshot:
    # Read just the leading metadata and the indexed first level. Never read millions of nodes.
    with report.open('rb') as stream:
        header = stream.read(65536).split(b'<script id="storage-metadata" type="application/json">', 1)
    if len(header) != 2:
        raise ValueError('Missing storage metadata')
    meta = json.loads(header[1].split(b'</script>', 1)[0])
    index = report.with_suffix('.sqlite3')
    with closing(sqlite3.connect(index.as_uri() + '?mode=ro', uri=True, timeout=0)) as db:
        state = dict(db.execute('SELECT key, value FROM metadata'))
        if (state.get('ready') != '1' or meta['version'] != 1 or state.get('root') != str(root)
                or any(state.get(k) != meta[k] for k in ('report_id', 'root', 'started', 'finished'))):
            raise ValueError('Mismatched storage report and index')
        node, size = db.execute("SELECT node_id, size FROM nodes WHERE parent_id IS NULL AND path='.'").fetchone()
        folders = dict(db.execute('SELECT path, size FROM nodes WHERE parent_id=? AND is_dir=1', (node,)))
        # Legacy reports predate the entry count in the header. IDs are numbered from 1.
        entries = meta.get('entries') or db.execute('SELECT MAX(node_id) FROM nodes').fetchone()[0]
    return _Snapshot(report, datetime.fromisoformat(meta['started']).astimezone(_BEIJING),
                     datetime.fromisoformat(meta['finished']).astimezone(_BEIJING), meta['complete'],
                     meta['error_count'], meta.get('permission_errors'), entries,
                     meta.get('interim_warning', ''), size, folders)


def _live_capacity(root: Path) -> None:
    interim = root / 'data' / 'Interim'
    paths = [root, root.home(), Path(root.anchor)]
    if interim.exists():
        paths.append(interim)
    try:
        expected = expected_interim(interim)
        if expected:
            paths.append(expected)
        mounts = linux_mounts()
    except (OSError, ValueError):
        mounts = {}
    seen: set[int] = set()
    for path in paths:
        try:
            device = path.stat().st_dev
            if device in seen:
                continue
            usage = shutil.disk_usage(path)
            name = filesystem_label(path, device, mounts)
            fraction = usage.free / usage.total if usage.total else 0
            low = fraction < _LOW_FREE
            message = (f'Storage | Live free space on {name}: {format_size(usage.free)} / '
                       f'{format_size(usage.total)} ({fraction:.1%})')
            if low:
                Logger.warning(message + f' | LOW: below {_LOW_FREE:.0%} free')
            else:
                Logger.stdout(message)
            seen.add(device)
        except OSError as exc:
            Logger.warning(f'Storage | Free space unavailable for {path} ({type(exc).__name__})')


def _log_change(current: _Snapshot, prior: _Snapshot) -> None:
    change = current.size - prior.size
    growth = sorted(((size - prior.directories.get(path, 0), path)
                     for path, size in current.directories.items()), reverse=True)
    top = ', '.join(f'{name} +{format_size(delta)}' for delta, name in growth[:5] if delta > 0)
    caveat = ' (partial coverage)' if not (current.complete and prior.complete) else ''
    Logger.stdout(f'Storage | Observed change since {prior.finished:%Y-%m-%d %H:%M:%S}{caveat}: '
                  f'{"+" if change >= 0 else "-"}{format_size(abs(change))} | '
                  f'Top five growing root directories: {top or "none"}')


def log_storage_summary(root: Path, folder: Path) -> None:
    """Report task status separately from the last usable snapshot, including after a failed scan."""
    now = datetime.now(_BEIJING)
    due = now.replace(hour=8, minute=30, second=0, microsecond=0)
    if now < due:
        due -= timedelta(days=1)
    Logger.stdout(f'Storage | Reusing saved reports | Next scan: {due + timedelta(days=1):%Y-%m-%d %H:%M} Beijing')
    _live_capacity(root)
    try:
        attempt = json.loads((folder / 'last_attempt.json').read_bytes())
        message = f"Storage | Last attempt: {attempt['started']} | {attempt['status']}"
        if attempt.get('duration') is not None:
            message += f" | Task time: {attempt['duration']:.1f}s"
        if attempt['status'] == 'published':
            Logger.stdout(message)
        else:
            Logger.warning(message)
    except FileNotFoundError:
        Logger.stdout('Storage | No scheduled task receipt yet')
    except (OSError, ValueError, KeyError, TypeError):
        Logger.warning('Storage | Unreadable scheduled task receipt')
    snapshots: list[_Snapshot] = []
    for report in sorted(folder.glob('storage_*.html'), reverse=True)[:2]:
        try:
            snapshots.append(_snapshot(report, root))
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
            Logger.warning(f'Storage | Snapshot unavailable: {report} ({type(exc).__name__})')
    if not snapshots:
        Logger.warning('Storage | No usable snapshot available')
        return
    current = snapshots[0]
    stale = current.finished < due
    duration = (current.finished - current.started).total_seconds()
    state = 'complete' if current.complete else 'partial'
    permissions = current.permission_errors if current.permission_errors is not None else 'unknown'
    message = (f'Storage | {current.finished:%Y-%m-%d %H:%M:%S} Beijing | {state} | '
               f'{"STALE" if stale else "current"} | Scan time: {duration:.0f}s | '
               f'Project: {format_size(current.size)} | Entries: {current.entries:,} | '
               f'Errors: {current.errors} (permission denied: {permissions})')
    if current.mount_warning:
        message += f' | Interim mount: {current.mount_warning}'
    if stale or current.mount_warning or not current.complete or current.errors:
        Logger.warning(message)
        Logger.conclude(message, level='warning')
    else:
        Logger.stdout(message)
    if len(snapshots) > 1:
        _log_change(current, snapshots[1])
    else:
        Logger.stdout('Storage | No previous snapshot for comparison')
    Logger.stdout(f'Storage | Report: {current.report}')
