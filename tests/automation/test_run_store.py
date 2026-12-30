"""Run ledger queries stay independent of dispatch, notifications and process termination."""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src.ops.scheduling import run_store

__all__ = ['RunStoreTest']


class RunStoreTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / 'runs #1.sqlite'

    def test_missing_ledger_and_legacy_schema_are_not_initialized(self):
        with patch.object(run_store, 'runtime_dir', return_value=self.root / 'missing'):
            self.assertEqual(run_store.active_runs(), [])
        self.assertFalse((self.root / 'missing').exists())
        with closing(sqlite3.connect(self.path)) as legacy, legacy:
            legacy.execute('CREATE TABLE runs(id TEXT PRIMARY KEY, data TEXT NOT NULL)')
            for phase in ('running', 'starting', 'terminating', 'finalizing', 'complete', 'deferred', 'killed'):
                legacy.execute('INSERT INTO runs VALUES(?, ?)', (phase, json.dumps(dict(id=phase, phase=phase))))
        original = self.path.read_bytes()
        self.assertCountEqual([row['id'] for row in run_store.active_runs(self.path)],
                              ['starting', 'running', 'terminating', 'finalizing'])
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_invalid_or_unreadable_ledger_does_not_mean_idle(self):
        self.path.write_bytes(b'not a run database')
        with self.assertRaises(sqlite3.DatabaseError):
            run_store.active_runs(self.path)
        self.path.write_bytes(b'')
        with self.assertRaises(sqlite3.OperationalError):
            run_store.active_runs(self.path)
        with closing(sqlite3.connect(self.path, isolation_level=None)) as owner:
            owner.execute('CREATE TABLE runs(id TEXT PRIMARY KEY, data TEXT NOT NULL)')
            owner.execute('CREATE TABLE installation_stops(id TEXT PRIMARY KEY)')
            with self.assertRaises(sqlite3.OperationalError):
                run_store.active_runs(self.path)

    def test_installer_stop_overrides_stale_running_writer_and_survives_reopen(self):
        store = run_store.RunStore(self.path)
        old = dict(id='first', phase='running', pid=12)
        store.put(old)
        store.put(dict(id='other', phase='running', pid=34))
        stop = dict(installation_stop='install', term_at=99)
        with closing(store.connect()) as connection, connection:
            connection.execute('INSERT INTO installation_stops VALUES(?, ?)', ('first', json.dumps(stop)))
        expected = [dict(old, **stop), dict(id='other', phase='running', pid=34)]
        self.assertCountEqual(store.active(), expected)
        self.assertCountEqual(run_store.active_runs(self.path), expected)
        store.put(old)
        self.assertCountEqual(run_store.RunStore(self.path).active(), expected)
        self.assertCountEqual(run_store.active_runs(self.path), expected)

    def test_cold_reader_and_process_scope_do_not_start_orchestrators(self):
        subprocess.run([sys.executable, '-B', '-c', """
from pathlib import Path
import sys
from src.ops.scheduling import run_store

store = run_store.RunStore(Path(sys.argv[1]))
run = dict(id='run1', phase='running', task_kind='non_production_model_update',
           owner='idle_worklist', model_update_work_id='update')
store.put(run)
assert not store.event(run, 'started', 'start')
assert not store.event(run, 'finished', 'finished')
assert run_store.active_runs(store.path) == [run]
from src.ops.scheduling import process_scope
assert not process_scope.previous_boot({})
assert not any(name.startswith(('src.ops.tasks.', 'src.api.', 'src.res.')) for name in sys.modules)
for name in ('runtime', 'run_notifications', 'maintenance_gate', 'idle_worklist',
             'model_update_notifications', 'runner', 'recovery', 'training_scheduler'):
    assert 'src.ops.scheduling.' + name not in sys.modules, name
""", str(self.path)], cwd=Path(__file__).resolve().parents[2], check=True, timeout=30)
