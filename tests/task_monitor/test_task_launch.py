"""Check task launch evidence from real Git checkouts through local and archived records."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from src.api.task_monitor.core import TaskMonitorRepository
from src.ops.tasks.remote import collect
from src.ops.tasks.remote_archive import TaskArchive
from src.ops.tasks.remote_transport import Publisher
from src.shared.artifact_config import Config
from src.ops.artifact_exchange.receiver import receive
from src.ops.debug_knowledge.shadow import collect as observe_logs
from src.ops.scheduling.run_store import RunStore
from src.ops.tasks.launch import capture_launch, parse_launch
from src.ops.tasks.task import TaskDatabase, TaskItem
from src.proj import PATH

__all__ = []


class LaunchTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.checkout = self.root / 'checkout'
        (self.checkout / 'src').mkdir(parents=True)
        (self.checkout / 'src' / '__version__.py').write_text("__version__ = '0.8.2'\n")
        self.git('init', '-q')
        self.commit()

    def git(self, *args):
        return subprocess.run(['git', '-C', str(self.checkout), '-c', 'user.email=test@example.invalid',
                               '-c', 'user.name=Test', '-c', 'commit.gpgSign=false', *args],
                              check=True, capture_output=True, text=True).stdout.strip()

    def commit(self):
        self.git('add', 'src')
        self.git('commit', '-qm', 'test fixture')
        return self.git('rev-parse', 'HEAD')

    def test_clean_dirty_experimental_and_unknown_git(self):
        head = self.git('rev-parse', 'HEAD')
        base = capture_launch(self.checkout)
        self.assertEqual((base['commit'], base['dirty'], base['experimental_revision']), (head, False, 0))
        manifest = self.checkout / 'src' / 'experimental_revision.json'
        manifest.write_text(json.dumps(dict(base_version='0.8.2', experimental_revision=1,
                                            history=[dict(id='e1', parent=head, changes={'a': 'a'*40})])))
        self.assertTrue(capture_launch(self.checkout)['dirty'])
        new = self.commit()
        stamp = capture_launch(self.checkout)
        self.assertEqual((stamp['version'], stamp['commit'], stamp['dirty']), ('0.8.2.1', new, False))
        self.assertEqual(parse_launch(json.dumps(stamp)), stamp)
        self.assertIsNone(parse_launch(dict(stamp, version='0.8.2')))
        with patch('src.ops.tasks.launch._git', side_effect=subprocess.TimeoutExpired('git', 2)):
            unknown = capture_launch(self.checkout)
            self.assertEqual((unknown['version'], unknown['commit']), ('0.8.2.1', ''))
        with patch('src.ops.tasks.launch._git', side_effect=[head.encode(), b'# branch.oid ' + new.encode()]):
            self.assertEqual(capture_launch(self.checkout)['commit'], '')
        manifest.write_text('bad')
        self.assertEqual(capture_launch(self.checkout)['version'], '')

    def test_task_start_survives_later_git_update_and_legacy_database(self):
        db_path = self.root / 'tasks.db'
        repo = TaskMonitorRepository(db_path, self.root / 'runtime')
        with (patch.object(TaskDatabase, 'get_db_path', return_value=db_path),
              patch('src.ops.scheduling.run_store.timeout_override', return_value={})):
            db = TaskDatabase()
            task = TaskItem(str(PATH.scpt / 'test.py'), create_time=111.0, status='starting').set_task_db(db)
            task.dump()
            first = self.git('rev-parse', 'HEAD')
            with patch.object(PATH, 'main', self.checkout):
                db.record_start(task.id, pid=101, start_time=112.0, claim=True)
            (self.checkout / 'src' / '__version__.py').write_text("__version__ = '0.8.3'\n")
            self.commit()
            db.update_task(task.id, status='complete', end_time=115.0)
            self.assertIsNotNone(db.get_task(task.id))
            row, = collect(repo, now=120)
            self.assertEqual((row['launch']['version'], row['launch']['commit']), ('0.8.2', first))
            with sqlite3.connect(db_path) as conn:
                conn.execute('DROP TRIGGER remove_task_launch')
                conn.execute('DROP TABLE task_launch')
            old, = collect(repo, now=120)
            self.assertNotIn('launch', old)
            TaskDatabase()
            self.assertNotIn('launch', collect(repo, now=120)[0])

    def test_run_store_publisher_archive_and_shadow_use_the_same_identity(self):
        runtime = self.root / 'runtime'
        log = self.root / 'task.log'
        log.write_text('Code version: 9.9.9\nGit commit: abcdef01\n')
        stamp = capture_launch(self.checkout)
        store = RunStore(runtime / 'scheduling' / 'runs.sqlite')
        store.put(dict(id='run', task='daily_update', phase='error', started_at=90, finished_at=100,
                       log_path=str(log), launch=stamp))
        rows = collect(TaskMonitorRepository(self.root / 'empty.db', runtime), now=101)
        share = self.root / 'share'
        (share / '.stfolder').mkdir(parents=True)
        cfg = Config(True, 'receiver', share, self.root / 'state', self.root / 'results', source_host='mac')
        pub = Publisher(share, self.root / 'private', 'mengkjin-server', cleanup='receiver_archive')
        finished, = pub.tick(rows, now=101)['tasks']
        self.assertEqual(finished['launch'], stamp)
        live, _ = observe_logs(pub.shared.parent, self.root / 'mail', 80, 110)
        self.assertEqual(live[0]['identity'], 'launch')
        with patch('src.ops.tasks.remote_archive.time', return_value=finished['expires_at'] + 1):
            receive(cfg)
        entries = TaskArchive(cfg).entries()
        self.assertEqual(entries[0].task['launch'], stamp)
        archived, _ = observe_logs(self.root / 'offline', self.root / 'mail', 80, 110, entries)
        self.assertEqual(archived[0]['commit'], stamp['commit'])
        self.assertEqual(archived[0]['version'], '0.8.2')
