"""SQLite connection context manager, backups, and datetime adapter for Python 3.12+."""
from __future__ import annotations
from collections.abc import Callable
from contextlib import closing
import os
import sqlite3
from tempfile import NamedTemporaryFile
from datetime import datetime
from pathlib import Path

from src.proj.core import strPath

__all__ = ['DBConnHandler']

# custom datetime adapter and converter to solve Python 3.12 deprecation warning
def adapt_datetime(dt):
    """Convert datetime to ISO format string for SQLite storage"""
    return dt.isoformat()

def convert_datetime(s):
    """Convert ISO format string back to datetime object"""
    return datetime.fromisoformat(s.decode())

# register custom adapter and converter
sqlite3.register_adapter(datetime, adapt_datetime)
sqlite3.register_converter("TIMESTAMP", convert_datetime)

class DBConnHandler:
    """
    Handler for sqlite database connection
    example:
        with DBConnHandler('path/to/db.db') as (conn, cursor):
            cursor.execute('SELECT * FROM table')
            cursor.fetchall()
    """
    def __init__(self, db_path: strPath):
        self.db_path = Path(db_path)
        self.reset()

    def reset(self):
        self.check_same_thread = False
        
    @staticmethod
    def get_connection(db_path: strPath , check_same_thread: bool = True) -> sqlite3.Connection:
        """Get database connection"""
        conn = sqlite3.connect(str(db_path), check_same_thread=check_same_thread, uri=True)
        conn.row_factory = sqlite3.Row  # allow to access rows as dictionaries
        return conn
    
    def __call__(self , check_same_thread = False):
        self.check_same_thread = check_same_thread
        return self
        
    def __enter__(self):
        self.conn = self.get_connection(self.db_path , check_same_thread = bool(self.check_same_thread))
        self.conn.__enter__()
        self.cursor = self.conn.cursor()
        return self.conn , self.cursor
    
    def __exit__(self, exc_type, exc_value, exc_tb):
        self.reset()
        self.conn.__exit__(exc_type, exc_value, exc_tb)

    def get_backup_path(self , suffix : str | None = None) -> Path:
        """Get database a backup path"""
        if suffix is None:
            suffix = datetime.now().strftime('%Y%m%d_%H%M%S')
        backup_name = f'{self.db_path.stem}_{suffix}'
        d = self.db_path.parent / 'backup'
        d.mkdir(parents=True, exist_ok=True)
        return d / f'{backup_name}.db'
    
    def all_backup_paths(self) -> list[Path]:
        """Get all backup paths that match the database name"""
        return list(self.db_path.parent.glob(f'backup/{self.db_path.stem}_*.db'))
    
    def backup(self, suffix: str | None = None) -> Path:
        """Save a consistent SQLite snapshot under an unused backup name."""
        target = self.get_backup_path(suffix)
        with NamedTemporaryFile(dir=target.parent, prefix='.snapshot-', delete_on_close=False) as staged:
            # Windows must release the temporary handle before SQLite opens the file.
            staged.close()
            uri = self.db_path.resolve().as_uri() + '?mode=ro'
            with (closing(self.get_connection(uri)) as source,
                  closing(self.get_connection(staged.name)) as destination):
                source.backup(destination)
            # Publish only a complete snapshot. Another backup in the same
            # second must never overwrite the selected source or a prior copy.
            candidate = target
            index = 1
            while True:
                try:
                    os.link(staged.name, candidate)
                except FileExistsError:
                    index += 1
                    candidate = target.with_stem(f'{target.stem}@{index}')
                else:
                    return candidate

    def restore(
        self,
        backup_path: strPath,
        *,
        required_tables: tuple[str, ...] | None = None,
        optional_tables: tuple[str, ...] = (),
        prepare: Callable[[sqlite3.Connection], None] | None = None,
    ) -> Path:
        """Restore in one write transaction and keep the source and original snapshots."""
        source = Path(backup_path)
        if not source.is_file():
            raise FileNotFoundError(source)
        if self.db_path.samefile(source) or not (
            source.suffix == '.db' and source.stem.startswith(f'{self.db_path.stem}_')
        ):
            raise ValueError(f'Backup file {source} is not for {self.db_path}')

        with closing(self.get_connection(self.db_path)) as conn, conn:
            conn.execute('ATTACH DATABASE ? AS snapshot', (source.resolve().as_uri() + '?mode=ro',))
            conn.execute('PRAGMA trusted_schema = OFF')
            conn.execute('BEGIN IMMEDIATE')
            if [row[0] for row in conn.execute('PRAGMA snapshot.integrity_check')] != ['ok']:
                raise ValueError(f'Backup file {source} failed the SQLite integrity check')
            live = self._tables(conn, 'main')
            saved = self._tables(conn, 'snapshot')
            required = live.difference(optional_tables) if required_tables is None else set(required_tables)
            if not required or not required <= live or not required <= saved:
                raise ValueError(f'Backup file {source} is missing required tables')

            if prepare is not None:
                prepare(conn)
            live = self._tables(conn, 'main')
            if saved - live:
                raise ValueError(f'Backup file {source} has an unexpected table layout')
            for name in sorted(saved):
                identifier = '"' + name.replace('"', '""') + '"'
                current_columns = [tuple(row) for row in conn.execute(f'PRAGMA main.table_info({identifier})')]
                saved_columns = [tuple(row) for row in conn.execute(f'PRAGMA snapshot.table_info({identifier})')]
                if current_columns != saved_columns:
                    raise ValueError(f'Backup file {source} has a different schema for {name}')

            original = self.backup()
            for name in sorted(live):
                identifier = '"' + name.replace('"', '""') + '"'
                conn.execute(f'DELETE FROM main.{identifier}')
                if name in saved:
                    conn.execute(f'INSERT INTO main.{identifier} SELECT * FROM snapshot.{identifier}')
            if conn.execute("SELECT 1 FROM main.sqlite_schema WHERE name = 'sqlite_sequence'").fetchone():
                conn.execute('DELETE FROM main.sqlite_sequence')
                if conn.execute("SELECT 1 FROM snapshot.sqlite_schema WHERE name = 'sqlite_sequence'").fetchone():
                    conn.execute('INSERT INTO main.sqlite_sequence SELECT * FROM snapshot.sqlite_sequence')
        return original

    @staticmethod
    def _tables(conn: sqlite3.Connection, schema: str) -> set[str]:
        return {
            row[1] for row in conn.execute(f'PRAGMA {schema}.table_list')
            if row[2] == 'table' and not row[1].startswith('sqlite_')
        }
