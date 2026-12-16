"""SQLite-backed history of task runs (status, timing, logs) under ``PATH.app_db``."""
from __future__ import annotations
from datetime import datetime
import sqlite3

from src.proj.core import strPath
from src.proj.env import PATH

__all__ = ['TaskRecorder']

class TaskRecorder:
    """Persist and query task execution records in ``task_record.db``."""

    def __init__(self , type : str , name : str | None = None , key : str | None = None):
        from src.proj.util.filesys.sqlite import DBConnHandler
        self._type = type
        self._name = name
        self._key = key
        
        self.db_path = self.get_db_path()
        self.conn_handler = DBConnHandler(self.db_path)
        self.initialize_database()

    def get_db_path(self):
        db_path = PATH.app_db / 'task_record.db'
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return db_path

    def task_type(self , type : str | None = None):
        if type is None: 
            return self._type
        else: 
            return type
    
    def task_name(self , name : str | None = None):
        if name is None: 
            assert self._name is not None, 'task_name must be set'
            return self._name
        else: 
            return name
    
    def task_key(self , key : str | None = None):
        if key is None: 
            assert self._key is not None, 'task_key must be set'
            return self._key
        else: 
            return key

    def initialize_database(self):
        """Initialize database and metadata"""    
        with self.conn_handler(check_same_thread = True) as (conn, cursor):
            conn.execute("""
                CREATE TABLE IF NOT EXISTS task_meta (
                    task_type TEXT PRIMARY KEY,
                    created_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

    def get_task_types(self):
        with self.conn_handler as (conn, cursor):
            cursor.execute('SELECT task_type FROM task_meta ORDER BY created_time')
            return [row['task_type'] for row in cursor.fetchall()]
        
    def ensure_task_type(self , type : str | None = None):
        """
        ensure task_type table exists, if not, create it
        """
        with self.conn_handler as (conn, cursor):
            self._create_task_table(conn, self.task_type(type))
            cursor.execute("""
                INSERT OR IGNORE INTO task_meta (task_type , created_time , last_updated)
                VALUES (?, ?, ?)
            """, (self.task_type(type), datetime.now(), datetime.now()))
    
    @staticmethod
    def _create_task_table(conn: sqlite3.Connection, task_type: str) -> None:
        name = '"' + task_type.replace('"', '""') + '"'
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {name} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_name TEXT NOT NULL,
                task_key TEXT NOT NULL,
                success BOOLEAN DEFAULT FALSE,
                complete_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                remark TEXT DEFAULT ''
            )
        """)

    def check_task_type(self , type : str | None = None) -> bool:
        """check if task group exists"""
        with self.conn_handler as (conn, cursor):
            cursor.execute('SELECT * FROM task_meta WHERE task_type = ?', (self.task_type(type),))
            return cursor.fetchone() is not None
    
    def mark_finished(self, name: str | None = None, key: str | None = None, remark: str | None = None, type : str | None = None):
        """mark task finished"""
        self.ensure_task_type(type)
        with self.conn_handler as (conn, cursor):   
            cursor.execute(f"""
                INSERT INTO {self.task_type(type)} (task_name, task_key, success, complete_time, remark)
                VALUES (?, ?, ?, ?, ?)
            """, (self.task_name(name), self.task_key(key), 1, datetime.now(), remark))
            
            cursor.execute("""
                UPDATE task_meta 
                SET last_updated = ?
                WHERE task_type = ?
            """, (datetime.now(), self.task_type(type)))

    def mark_failed(self, name: str | None = None, key: str | None = None, remark: str | None = None, type : str | None = None):
        """mark task finished"""
        self.ensure_task_type(type)
        with self.conn_handler as (conn, cursor):   
            cursor.execute(f"""
                INSERT INTO {self.task_type(type)} (task_name, task_key, success, complete_time, remark)
                VALUES (?, ?, ?, ?, ?)
            """, (self.task_name(name), self.task_key(key), 0 , datetime.now(), remark))
            
            cursor.execute("""
                UPDATE task_meta 
                SET last_updated = ?
                WHERE task_type = ?
            """, (datetime.now(), self.task_type(type)))
    
    def is_finished(self, name: str | None = None, key: str | None = None, type : str | None = None) -> bool:
        """check if task is finished"""
        if not self.check_task_type(type): 
            return False
        with self.conn_handler as (conn, cursor):
            cursor.execute(f"""
                SELECT 1 FROM {self.task_type(type)}
                WHERE task_name = ? AND task_key = ? AND success = 1 LIMIT 1
            """, (self.task_name(name), self.task_key(key)))
            return cursor.fetchone() is not None
    
    def get_task_info(self, name: str | None = None, key: str | None = None, type : str | None = None):
        """get task info"""
        if not self.check_task_type(type): 
            return None 
        with self.conn_handler as (conn, cursor):
            cursor.execute(f"""
                SELECT task_name, task_key, success, complete_time, remark 
                FROM {self.task_type(type)} 
                WHERE task_name = ? AND task_key = ?
            """, (self.task_name(name), self.task_key(key)))
            
            result = cursor.fetchone()
            if result:
                return {
                    'task_name': result[0],
                    'task_key': result[1],
                    'complete_time': result['complete_time'],
                    'remark': result['remark']
                }
            return None
    
    def clear_task(self, name: str | None = None, type : str | None = None) -> bool:
        """clear task group"""
        if not self.check_task_type(type): 
            return False
        with self.conn_handler as (conn, cursor):
            cursor.execute(f"""
                DELETE FROM {self.task_type(type)} 
                WHERE task_name = ?
            """, (self.task_name(name),))
            return True
    
    def get_finished_tasks(self, name: str | None = None, type : str | None = None):
        """get finished tasks"""
        if not self.check_task_type(type): 
            return []
        with self.conn_handler as (conn, cursor):
            cursor.execute(f"""
                SELECT task_key, success, complete_time, remark 
                FROM {self.task_type(type)} 
                WHERE task_name = ?
            """, (self.task_name(name),))
            return [row for row in cursor.fetchall()]

    def delete_task(self, name: str | None = None, key: str | None = None, type : str | None = None):
        """delete task"""
        if not self.check_task_type(type): 
            return
        with self.conn_handler as (conn, cursor):
            cursor.execute(f"""
                DELETE FROM {self.task_type(type)} 
                WHERE task_name = ? AND task_key = ?
            """, (self.task_name(name), self.task_key(key)))

    def clear_database(self):
        """Clear database , will backup the database before clearing"""
        self.conn_handler.backup()
        with self.conn_handler as (conn, cursor):
            for table in cursor.execute('SELECT name FROM sqlite_master WHERE type = "table"'):
                cursor.execute(f'DELETE FROM {table}')
        self.initialize_database()

    def get_backup_paths(self):
        return self.conn_handler.all_backup_paths()
    
    def restore_backup(self, backup_path: strPath) -> None:
        """Restore historical task groups and keep both snapshots."""
        self.conn_handler.restore(
            backup_path, required_tables=('task_meta',), prepare=self._prepare_restore,
        )

    @classmethod
    def _prepare_restore(cls, conn: sqlite3.Connection) -> None:
        for row in conn.execute('SELECT task_type FROM snapshot.task_meta'):
            if not isinstance(row[0], str) or not row[0].isidentifier() or row[0] == 'task_meta':
                raise ValueError(f'Invalid task group in backup: {row[0]!r}')
            table = conn.execute(
                "SELECT 1 FROM snapshot.sqlite_schema WHERE type = 'table' AND name = ?", (row[0],),
            ).fetchone()
            if table is None:
                raise ValueError(f'Backup is missing task group {row[0]!r}')
            cls._create_task_table(conn, row[0])
