"""Mirror sealed PIT evidence to the review host under the remote monitor publication lock."""
from __future__ import annotations

from contextlib import closing
import gzip
from hashlib import sha256
from pathlib import Path
import sqlite3

from src.ops.artifact_exchange.share import RUNTIME_STATE
from src.ops.tasks.log_handoff import task_key
from src.proj import Logger

from .financial_journal import ConflictJournal, REPLAY_REVISION, journal_path

__all__ = ['publish_pages', 'publish_pending']


def publish_pages(journal: ConflictJournal, shared: Path, host: str, *, limit: int = 8) -> None:
    """Acknowledge each immutable file only after atomic publication, then update the index."""
    destination = RUNTIME_STATE.root(shared) / task_key(host) / REPLAY_REVISION
    RUNTIME_STATE.require_share(shared)
    for _ in range(limit):
        page = journal.seal_page()
        if page is None:
            break
        data = gzip.compress(page.data, mtime=0)
        digest = sha256(data).hexdigest()
        name = f'{page.first:012}-{page.last:012}-{digest}.jsonl.gz'
        RUNTIME_STATE.publish_bytes(destination / name, data)
        journal.confirm_page(page, digest)

    head = {'host': host, 'revision': REPLAY_REVISION, 'published': journal.published(), 'recorded': journal.recorded()}
    if RUNTIME_STATE.document(destination / 'index.json') != head:
        RUNTIME_STATE.publish_json(destination / 'index.json', head)


def publish_pending(shared: Path, host: str) -> None:
    """Single publisher called by the remote monitor under its existing publication lock."""
    path = journal_path()
    if not path.is_file():
        return
    try:
        with closing(sqlite3.connect(path, timeout=30)) as db:
            publish_pages(ConflictJournal(db), shared, host)
    except (OSError, ValueError, sqlite3.Error) as exc:
        Logger.warning(f'PIT archive delivery pending, journal retained: {exc}')
