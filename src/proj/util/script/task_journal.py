"""Durable task completion and output metadata independent of SQLite locks."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from src.proj import PATH
from src.shared.file_ops import atomic_json

__all__ = ['journal_path', 'read_journal', 'save_journal', 'database_busy']


def journal_path(task_id: str, kind: str) -> Path:
    return PATH.runtime / 'task_journal' / kind / (sha256(task_id.encode()).hexdigest() + '.json')


def read_journal(task_id: str, kind: str) -> dict:
    try:
        data = json.loads(journal_path(task_id, kind).read_text())
    except FileNotFoundError:
        return {}
    if data['task_id'] != task_id:
        raise ValueError('Task journal identity mismatch')
    return data['data']


def save_journal(task_id: str, kind: str, data: dict) -> None:
    atomic_json(journal_path(task_id, kind), {'task_id': task_id, 'data': data})


def database_busy(exc: sqlite3.OperationalError) -> bool:
    code = getattr(exc, 'sqlite_errorcode', None)
    return (code is not None and code & 255 in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
            or str(exc) in ('database is locked', 'database table is locked'))
