"""Journal conflicts before warning deduplication and mirror sealed pages to the review Mac."""
from __future__ import annotations

from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import asdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from time import time_ns

import numpy as np
import pandas as pd

from src.ops.artifact_exchange.share import RUNTIME_STATE
from src.ops.tasks.log_handoff import task_key
from src.proj import Logger, MACHINE, PATH

__all__ = ['replay_conflict_archive', 'record_review', 'publish_pending', 'REPLAY_REVISION']

REPLAY_REVISION = 'financial_history_replay_v2'
_PAGE_SIZE = 512


def _folder() -> Path:
    return PATH.local / MACHINE.name / REPLAY_REVISION


class _Journal:
    """A single append-only sequence across resumes and parallel calculators."""

    def __init__(self, db: sqlite3.Connection, identity: dict):
        self.db = db
        self.identity = identity
        self.db.execute('PRAGMA busy_timeout=30000')
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=NORMAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, body TEXT NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS pages (last_id INTEGER PRIMARY KEY, digest TEXT NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS pending (first_id INTEGER PRIMARY KEY, last_id INTEGER NOT NULL)')

    def append(self, kind: str, key: str, details: dict):
        body = json.dumps(dict(kind=kind, key=key, timestamp_ns=time_ns(), identity=self.identity, **details),
                          ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        with self.db:
            self.db.execute('INSERT INTO events(body) VALUES (?)', (body,))

    def conflict(self, key: str, values: tuple[str, ...], factor: str, day: int | np.integer,
                 asof: int | np.integer, rows: pd.DataFrame):
        self.append('blocked', key, dict(candidates=values, factor=factor, factor_day=int(day), asof=int(asof),
                                         rows=json.loads(rows.to_json(orient='records', double_precision=15))))

    def publish(self, shared: Path, host: str, *, limit: int = 8):
        """Publish consecutive IDs under the single remote monitor publisher lock."""
        destination = RUNTIME_STATE.root(shared) / task_key(host) / REPLAY_REVISION
        RUNTIME_STATE.require_share(shared)
        for _ in range(limit):
            last = self.db.execute('SELECT coalesce(max(last_id), 0) FROM pages').fetchone()[0]
            # Seal the endpoint before I/O. A crash after rename cannot extend this page on retry.
            with self.db:
                self.db.execute('INSERT OR IGNORE INTO pending SELECT ?, min(max(id), ?) FROM events HAVING max(id)>?',
                                (last + 1, last + _PAGE_SIZE, last))
            pending = self.db.execute('SELECT last_id FROM pending WHERE first_id=?', (last + 1,)).fetchone()
            if not pending:
                break
            stop = pending[0]
            rows = self.db.execute('SELECT id, body FROM events WHERE id>? AND id<=? ORDER BY id',
                                   (last, stop)).fetchall()
            if len(rows) != stop - last:
                raise ValueError('Missing financial journal records')
            data = gzip.compress(('\n'.join(body for _, body in rows) + '\n').encode(), mtime=0)
            digest = sha256(data).hexdigest()
            name = f'{last + 1:012}-{stop:012}-{digest}.jsonl.gz'
            RUNTIME_STATE.publish_bytes(destination / name, data)
            with self.db:
                self.db.execute('INSERT INTO pages VALUES (?, ?)', (stop, digest))
                self.db.execute('DELETE FROM pending WHERE first_id=?', (last + 1,))

        total = self.db.execute('SELECT coalesce(max(id), 0) FROM events').fetchone()[0]
        published = self.db.execute('SELECT coalesce(max(last_id), 0) FROM pages').fetchone()[0]
        head = {'host': host, 'revision': REPLAY_REVISION, 'published': published, 'recorded': total}
        if RUNTIME_STATE.document(destination / 'index.json') != head:
            RUNTIME_STATE.publish_json(destination / 'index.json', head)


_ACTIVE: ContextVar[_Journal | None] = ContextVar('financial_replay_archive', default=None)


def record_review(key: str, entry: dict, receipt: dict) -> None:
    """Mirror the frozen identity and every observed boundary, including later-only losses."""
    if (journal := _ACTIVE.get()) is not None:
        journal.append('review', key, dict(entry=entry, receipt=receipt))


def publish_pending(shared: Path, host: str) -> None:
    """Single publisher called by the remote monitor under its existing publication lock."""
    path = _folder() / 'conflicts.sqlite'
    if not path.is_file():
        return
    try:
        with closing(sqlite3.connect(path, timeout=30)) as db:
            _Journal(db, {}).publish(shared, host)
    except (OSError, ValueError, sqlite3.Error) as exc:
        Logger.warning(f'PIT archive delivery pending, journal retained: {exc}')


@contextmanager
def replay_conflict_archive():
    """Keep the durable producer separate from the network and the ordinary PIT log."""
    from src.data.loader.financial_data import financial_conflict_recorder
    from src.ops.factor_replay_worker import replay_identity
    folder = _folder()
    folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(folder / 'conflicts.sqlite', timeout=30)) as db:
        journal = _Journal(db, asdict(replay_identity('financial')))
        token = _ACTIVE.set(journal)
        try:
            with financial_conflict_recorder(journal.conflict):
                yield
        finally:
            _ACTIVE.reset(token)
