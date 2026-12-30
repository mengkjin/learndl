"""Durable, observation-based Git operation blockage notifications."""
from __future__ import annotations

__all__ = ['WAIT_SECONDS', 'MARKERS', 'stamp', 'observe', 'observe_changes']
import json
import time
from pathlib import Path
import uuid
from datetime import datetime, timezone

from .upgrade_mail_store import UpgradeMailStore

WAIT_SECONDS = 3600
MARKERS = ('MERGE_HEAD', 'REBASE_HEAD', 'CHERRY_PICK_HEAD', 'REVERT_HEAD',
           'rebase-merge', 'rebase-apply', 'sequencer', 'index.lock')


def stamp(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


def observe(root, markers, *, now=None):
    from src.proj import MACHINE
    now = time.time() if now is None else now
    repository = str(root.resolve())
    with UpgradeMailStore().connect() as db:
        db.execute('CREATE TABLE IF NOT EXISTS git_operation_notice '
                   '(repository TEXT PRIMARY KEY, first_seen REAL NOT NULL, notice_id TEXT)')
        db.execute('BEGIN IMMEDIATE')
        if not markers:
            db.execute('DELETE FROM git_operation_notice WHERE repository=?', (repository,))
            return
        db.execute('INSERT OR IGNORE INTO git_operation_notice VALUES (?,?,NULL)', (repository, now))
        first, notice_id = db.execute('SELECT first_seen,notice_id FROM git_operation_notice WHERE repository=?',
                                     (repository,)).fetchone()
        if notice_id or now - first < WAIT_SECONDS:
            return
        key = 'operation-' + uuid.uuid4().hex
        body = (f'Host: {MACHINE.name}\nRepository: {repository}\n'
                'Operation: Automatic Git update (origin/master)\n'
                f'First observed blocked: {stamp(first)}\nEvidence captured: {stamp(now)}\n'
                f'Observed wait: {int(now-first)} seconds\n'
                'Reason: Git lock or unfinished operation markers prevent automatic update.\n')
        for item in markers:
            body += f'Marker: {item["path"]}; modified: {stamp(item["mtime"])}; size: {item["size"]} bytes\n'
        # Diagnostic evidence only; proximity never proves ownership of a lock.
        try:
            from .config import runtime_dir
            audit = json.loads((runtime_dir() / 'git-timeout.json').read_text())
            if audit.get('repository') == repository:
                body += 'Last updater timeout (not proof of lock ownership): ' + json.dumps(audit) + '\n'
        except (OSError, ValueError):
            body += 'Updater timeout evidence: unavailable.\n'
        body += ('No locks were removed. File age does not establish that a lock is stale.\n'
                 'Inspect system-level service logs: sudo journalctl -u learndl-git-update.service -n 100 --no-pager\n'
                 'Pause the actual Git timer and verify Git processes/open files before manually moving a stale lock. '
                 'Do not remove .git/index or unfinished merge/rebase markers as a lock repair.\n'
                 'This continuous episode is notified once; delivery retries reuse this snapshot. '
                 'A subsequent observation without these markers resets notification suppression.')
        UpgradeMailStore.insert(db, key, dict(kind='git_operation', host=MACHINE.name, body=body))
        db.execute('UPDATE git_operation_notice SET notice_id=? WHERE repository=?', (key, repository))


def observe_changes(root: Path, status: str) -> None:
    """Atomically enqueue once per observed dirty episode, independent of file churn."""
    from src.proj import MACHINE
    repository = str(root.resolve())
    with UpgradeMailStore().connect() as db:
        db.execute('CREATE TABLE IF NOT EXISTS git_repository_notice '
                   '(repository TEXT PRIMARY KEY, notice_id TEXT NOT NULL)')
        db.execute('BEGIN IMMEDIATE')
        # Nullable first_seen keeps already-notified legacy records suppressed.
        columns = {row[1] for row in db.execute('PRAGMA table_info(git_repository_notice)')}
        if 'first_seen' not in columns:
            db.execute('ALTER TABLE git_repository_notice ADD COLUMN first_seen REAL')
        if not status:
            db.execute('DELETE FROM git_repository_notice WHERE repository=?', (repository,))
            return
        now = time.time()
        db.execute("INSERT OR IGNORE INTO git_repository_notice(repository,notice_id,first_seen) VALUES (?,'',?)",
                   (repository, now))
        old_notice, first_seen = db.execute(
            'SELECT notice_id,first_seen FROM git_repository_notice WHERE repository=?', (repository,)).fetchone()
        if old_notice or now - first_seen < WAIT_SECONDS:
            return
        notice_id = 'dirty-' + uuid.uuid4().hex
        lines = status.splitlines()
        data = dict(kind='dirty_repository', host=MACHINE.name, repository=repository,
                    observed_at=datetime.now(timezone.utc).isoformat(),
                    first_seen=datetime.fromtimestamp(first_seen, timezone.utc).isoformat(),
                    waited_seconds=int(now-first_seen), file_status=lines[:100], entry_count=len(lines))
        UpgradeMailStore.insert(db, notice_id, data)
        db.execute('UPDATE git_repository_notice SET notice_id=? WHERE repository=?', (notice_id, repository))
