"""Query operational SQLite records without creating or writing a database."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3
from typing import Any

__all__ = ['read_connection', 'read_rows']


@contextmanager
def read_connection(path: Path, *, timeout: float = 2) -> Iterator[sqlite3.Connection]:
    """Open an existing evidence store for queries, including streaming large records."""
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=timeout)) as db:
        db.execute('PRAGMA query_only=ON')
        yield db


def read_rows(
    path: Path, query: str, parameters: Sequence[object] = (), *, strict: bool = False,
) -> list[tuple[Any, ...]]:
    """Read records with the same missing-store and strict-error behavior as the monitor."""
    if not path.is_file():
        return []
    try:
        with read_connection(path) as db:
            return db.execute(query, parameters).fetchall()
    except (sqlite3.Error, OSError):
        if strict:
            raise
        return []
