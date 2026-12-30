"""Keep the append-only PIT event log and its sealed page boundaries across restarts."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sqlite3
from time import time_ns

from src.ops.financial_replay_admission import REPLAY_GENERATION_ENV, REVIEWED_REPLAY

__all__ = ['REPLAY_REVISION', 'journal_path', 'JournalPage', 'ConflictJournal']

REPLAY_REVISION = 'financial_history_replay_v3'
_PAGE_SIZE = 512


def journal_path() -> Path:
    """Resolve the existing host journal or the separately mounted reviewed generation."""
    from src.proj import MACHINE, PATH

    revision = REVIEWED_REPLAY if os.environ.get(REPLAY_GENERATION_ENV) else REPLAY_REVISION
    return PATH.local / MACHINE.name / revision / 'conflicts.sqlite'


@dataclass(frozen=True)
class JournalPage:
    first: int
    last: int
    data: bytes


class ConflictJournal:
    """Coordinate appenders with one external publisher through the original WAL tables."""

    def __init__(self, db: sqlite3.Connection):
        self.db = db
        self.db.execute('PRAGMA busy_timeout=30000')
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=NORMAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, body TEXT NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS pages (last_id INTEGER PRIMARY KEY, digest TEXT NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS pending (first_id INTEGER PRIMARY KEY, last_id INTEGER NOT NULL)')

    def append(self, kind: str, key: str, identity: dict, details: dict) -> None:
        body = json.dumps(dict(kind=kind, key=key, timestamp_ns=time_ns(), identity=identity, **details),
                          ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        with self.db:
            self.db.execute('INSERT INTO events(body) VALUES (?)', (body,))

    def review_prefix(self) -> Iterator[dict]:
        """Never infer approvals from conflicts observed after factor calculation began."""
        with closing(self.db.execute('SELECT body FROM events ORDER BY id')) as cursor:
            for body, in cursor:
                event = json.loads(body)
                if event.get('factor_day'):
                    break
                if event['kind'] == 'review':
                    yield event

    def seal_page(self) -> JournalPage | None:
        """Freeze the endpoint before I/O so a crash cannot extend a partially sent page."""
        first = self.published() + 1
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO pending SELECT ?, min(max(id), ?) FROM events HAVING max(id)>=?',
                            (first, first + _PAGE_SIZE - 1, first))
        pending = self.db.execute('SELECT last_id FROM pending WHERE first_id=?', (first,)).fetchone()
        if not pending:
            return None
        last = pending[0]
        rows = self.db.execute('SELECT body FROM events WHERE id>=? AND id<=? ORDER BY id', (first, last)).fetchall()
        if len(rows) != last - first + 1:
            raise ValueError('Missing financial journal records')
        return JournalPage(first, last, ('\n'.join(body for body, in rows) + '\n').encode())

    def confirm_page(self, page: JournalPage, digest: str) -> None:
        """Commit the receipt and retire the pending boundary in one transaction."""
        with self.db:
            self.db.execute('INSERT INTO pages VALUES (?, ?)', (page.last, digest))
            self.db.execute('DELETE FROM pending WHERE first_id=?', (page.first,))

    def recorded(self) -> int:
        return self.db.execute('SELECT coalesce(max(id), 0) FROM events').fetchone()[0]

    def published(self) -> int:
        return self.db.execute('SELECT coalesce(max(last_id), 0) FROM pages').fetchone()[0]
