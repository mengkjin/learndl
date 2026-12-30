"""Durable upgrade notices, patch batch handoff and delivery receipts in runs.sqlite."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3

from src.ops.patch_ledger import connect, ledger_path

from .config import runtime_dir
from .run_store import RunStore

__all__ = ['UpgradeMailStore', 'queue_completed_batches', 'version_failure_mail_status']


class UpgradeMailStore:
    """Reuse the scheduling database and the original outbox schema across checkouts."""

    def __init__(self) -> None:
        directory = runtime_dir()
        self._runtime = directory.parent
        self._runs = RunStore(directory / 'runs.sqlite')
        with self.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS git_update_mail '
                       '(id TEXT PRIMARY KEY, data TEXT NOT NULL, sent INTEGER NOT NULL DEFAULT 0)')

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        with closing(self._runs.connect()) as db, db:
            yield db

    @staticmethod
    def insert(db: sqlite3.Connection, key: str, data: dict) -> None:
        """Commit an episode notice in the same transaction as its suppression state."""
        db.execute('INSERT INTO git_update_mail(id,data) VALUES (?,?)', (key, json.dumps(data)))

    def enqueue(self, key: str, packet: str) -> None:
        """Preserve the original message and receipt on retries."""
        with self.connect() as db:
            db.execute('INSERT OR IGNORE INTO git_update_mail(id,data) VALUES (?,?)', (key, packet))

    def import_completed_batches(self) -> None:
        def enqueue(batch_id: str, data: str) -> None:
            self.enqueue('version-success-' + batch_id, data)

        queue_completed_batches(self._runtime, enqueue)

    def get(self, key: str) -> dict | None:
        with self.connect() as db:
            row = db.execute('SELECT data FROM git_update_mail WHERE id=?', (key,)).fetchone()
        return json.loads(row[0]) if row is not None else None

    def pending(self, notice_id: str | None) -> list[tuple[str, str]]:
        with self.connect() as db:
            return db.execute('SELECT id,data FROM git_update_mail WHERE sent=0' +
                              (' AND id=?' if notice_id else ''), (notice_id,) if notice_id else ()).fetchall()

    def mark_sent(self, key: str) -> None:
        with self.connect() as db:
            db.execute('UPDATE git_update_mail SET sent=1 WHERE id=?', (key,))

    def mark_archive_retained(self, key: str, data: dict) -> None:
        with self.connect() as db:
            db.execute('UPDATE git_update_mail SET data=? WHERE id=?',
                       (json.dumps(dict(data, archive_retained=True)), key))

    def mark_attempted(self, key: str, data: dict) -> None:
        with self.connect() as db:
            db.execute('UPDATE git_update_mail SET data=? WHERE id=? AND sent=0',
                       (json.dumps(dict(data, delivery_attempted=True)), key))


def queue_completed_batches(runtime: Path, enqueue: Callable[[str, str], None]) -> None:
    """Transfer committed batch notices to the mail outbox before acknowledging them."""
    if not ledger_path(runtime).is_file():
        return
    with closing(connect(runtime, readonly=True)) as db:
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='completed_batches'").fetchone() is None:
            return
        pending = db.execute('SELECT id, data FROM completed_batches WHERE queued=0 ORDER BY rowid').fetchall()
    if not pending:
        return
    for notice in pending:
        enqueue(notice['id'], notice['data'])
    with closing(connect(runtime)) as db, db:
        db.executemany('UPDATE completed_batches SET queued=1 WHERE id=?', [(row['id'],) for row in pending])


def version_failure_mail_status(attempt_id: str) -> str:
    """Read the failure notice status without creating the mail store."""
    path = runtime_dir() / 'runs.sqlite'
    try:
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as connection:
            row = connection.execute('SELECT sent,data FROM git_update_mail WHERE id=?',
                                     ('version-' + attempt_id,)).fetchone()
    except (OSError, sqlite3.Error):
        return 'unavailable'
    if row is None:
        return 'not queued'
    if row[0]:
        return 'SMTP accepted'
    return 'waiting for retry' if json.loads(row[1]).get('delivery_attempted') else 'queued'
