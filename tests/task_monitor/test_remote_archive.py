"""Permanent remote output through the normal receiver and Task Center APIs."""
from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from src.api.task_monitor.core import TaskMonitorRepository
from src.ops.tasks.remote import publish_once
from src.ops.tasks.remote_archive import TaskArchive
from src.ops.tasks.remote_transport import Publisher, RETENTION, handoff_path
from src.ops.tasks.log_handoff import task_key
from src.api.task_monitor.web_api import TaskCenter
from src.shared.artifact_config import Config
from src.ops.artifact_exchange.receiver import receive
from src.shared.file_ops import atomic_json
from tests.task_monitor.test_core import _create_database

__all__ = []


class TaskArchiveTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.share = self.root / 'sync'
        (self.share / '.stfolder').mkdir(parents=True)
        self.config = Config(True, 'receiver', self.share, self.root / '.local_resources/artifact_exchange',
                             self.root / 'results', source_host='mac')
        self.server = 'mengkjin-server'
        self.publisher = self.new_publisher()
        self.index = self.publisher.shared / 'index.json'
        self.archive = TaskArchive(self.config)
        self.log = self.root / 'task.md'
        task_id = 'run'
        self.task = dict(task_id=task_id, script='train.py', status='running', start_time=100, log=str(self.log))
        self.identity = task_key(task_id)
        self.directory = self.publisher.shared / 'tasks' / self.identity
        self.receipt = self.publisher.shared / handoff_path(self.identity, 'received')
        self.release = self.publisher.shared / handoff_path(self.identity, 'released')

    def new_publisher(self, *, cleanup='receiver_archive'):
        return Publisher(self.share, self.root / 'server-private', self.server, cleanup=cleanup)

    def receive_at(self, now):
        with patch('src.ops.tasks.remote_archive.time', return_value=now):
            return receive(self.config)

    def test_plain_receiver_archives_log_evidence_without_loading_dashboard(self):
        self.log.write_text('Updated models: nn@gru@headless\n')
        self.task.update(script='6_production_model_update.py', status='complete', end_time=120)
        finished, = self.publisher.tick([self.task], now=120)['tasks']
        # Run the receiver in an interpreter in which the web app has never been imported.
        subprocess.run([sys.executable, '-B', '-c', """
from pathlib import Path
import sys
from unittest.mock import patch

from src.shared.artifact_config import Config
from src.ops.artifact_exchange.receiver import receive
from src.ops.debug_knowledge import shadow
from src.ops.tasks.remote_archive import TaskArchive
from src.ops.tasks.remote_reader import RemoteCache

root = Path(sys.argv[1])
config = Config(True, 'receiver', root / 'sync', root / '.local_resources/artifact_exchange',
                root / 'results', source_host='mac')
with patch('src.ops.tasks.remote_archive.time', return_value=float(sys.argv[2])):
    result, = receive(config)
    assert result['status'] == 'task_archived'
    assert receive(config) == []
entry, = TaskArchive(config).entries()
assert entry.task['training_evidence']['model'] == 'nn@gru@headless'
cache = RemoteCache()
manifest = cache.document(entry.path, member='manifest.json')
assert cache.text(entry.path, manifest, 0, manifest['offset']) == 'Updated models: nn@gru@headless\\n'
assert not any(name == 'src.api' or name.startswith('src.api.') for name in sys.modules)
""", str(self.root), str(finished['expires_at'] + 1)], cwd=Path(__file__).resolve().parents[2],
                       check=True, timeout=45)
        archived, = self.archive.entries()
        self.assertEqual(json.loads(self.receipt.read_text()), {'manifest_sha256': archived.manifest_sha256})
        self.assertEqual(archived.task['training_evidence']['model'], 'nn@gru@headless')

    def test_production_title_from_legacy_archive_without_evidence(self):
        self.log.write_text('Running test\n' * 4000 + 'Updated models: nn@gru@archive_model\n')
        self.task.update(script='6_production_model_update.py', status='complete', end_time=120)
        finished, = self.publisher.tick([self.task], now=120)['tasks']
        predicate = 'src.ops.tasks.training_evidence.is_production_update_script'
        with patch(predicate, return_value=False):
            self.assertEqual(self.receive_at(finished['expires_at'] + 1)[0]['status'], 'task_archived')
        archived, = self.archive.entries()
        self.assertNotIn('training_evidence', archived.task)
        self.index.unlink()
        center = TaskCenter(TaskMonitorRepository(self.root / 'empty.sqlite', self.root / 'runtime'),
                            self.share, local_host='mac', archive=self.archive)
        page = center.combined_list('finished', dict(window='history', script='archive_model'))
        row, = page['tasks']
        self.assertEqual(row['display_name'], 'nn@gru@archive_model')

    def test_offline_receiver_retries_and_can_resume_after_release(self):
        self.log.write_bytes(b'first generation\n' + b'old line\n' * 100)
        self.publisher.tick([self.task], now=100)
        self.log.write_bytes(b'<span style="color: red">final generation</span>\n')
        self.task.update(status='complete', end_time=120)
        finished, = self.publisher.tick([self.task], now=120)['tasks']
        self.assertTrue(finished['gap'])
        due = finished['expires_at']
        self.assertEqual(self.receive_at(due - 1), [])
        reprise = due + RETENTION
        self.assertEqual(len(self.new_publisher().tick([], now=reprise)['tasks']), 1)
        missing = self.directory / finished['segments'][0]['file']
        temporary = self.root / 'late.bin'
        missing.rename(temporary)
        self.assertEqual(self.receive_at(reprise), [])
        self.assertFalse(self.receipt.exists())
        temporary.rename(missing)
        with patch('src.ops.tasks.remote_archive._write_archive', side_effect=OSError('disk full')):
            self.assertEqual(self.receive_at(reprise)[0]['status'], 'failed')
        self.assertFalse(self.receipt.exists())
        self.assertTrue(missing.exists())
        self.assertEqual(self.receive_at(reprise)[0]['status'], 'task_archived')
        self.assertEqual(len(self.archive.entries()), 1)
        archived = self.archive.entries()[0]
        self.assertEqual(archived.path.parent, self.config.results / 'external/task_center/mengkjin-server')
        self.assertTrue(self.archive.index.is_relative_to(self.config.state))
        self.assertFalse(archived.path.is_relative_to(self.share))
        matching = json.loads(self.receipt.read_text())
        atomic_json(self.receipt, {'manifest_sha256': 'wrong'})
        self.assertEqual(len(self.new_publisher().tick([], now=reprise + 1)['tasks']), 1)
        self.receive_at(reprise + 1)  # Reissue a stale receipt without rearchiving.
        atomic_json(self.release, matching)
        self.assertEqual(self.receive_at(reprise + 1), [])
        self.assertTrue(self.directory.exists())  # Release arrived before the refreshed index.

        def interrupt(path, value):
            if path.name == 'state.json':
                raise OSError('publisher stopped after releasing the index')
            atomic_json(path, value)

        with patch('src.ops.tasks.remote_transport.atomic_json', side_effect=interrupt):
            with self.assertRaises(OSError):
                self.new_publisher().tick([], now=reprise + 2)
        self.assertEqual(self.receive_at(reprise + 2)[0]['status'], 'task_released')
        self.assertFalse(self.directory.exists())
        self.assertFalse(self.receipt.exists())
        self.assertEqual(self.new_publisher().tick([self.task], now=reprise + 3)['tasks'], [])
        self.assertEqual(self.receive_at(reprise + 3)[0]['status'], 'task_released')
        self.assertFalse(self.release.exists())
        self.assertTrue(archived.available())

        center = TaskCenter(TaskMonitorRepository(self.root / 'empty.sqlite', self.root / 'runtime'),
                            self.share, local_host='mac', archive=TaskArchive(self.config))
        args = dict(host=task_key(self.server), task='run')
        detail = center.remote_detail(args)
        self.assertTrue(detail['archived'])
        self.assertTrue(detail['gap'])
        first = center.remote_output(dict(args, generation='0'), 'text')['content']
        colored = center.remote_output(args, 'colored')['content']
        final = center.remote_output(args, 'text')['content']
        assert isinstance(first, str) and isinstance(colored, str) and isinstance(final, str)
        self.assertIn('first generation', first)
        self.assertIn('style="color:red"', colored.replace(' ', ''))
        self.assertIn('final generation', final)

    def test_legacy_archives_early_and_reuses_zip_when_publisher_upgrades(self):
        self.log.write_text('legacy output\n')
        self.task.update(status='complete', end_time=120)
        previous = self.new_publisher(cleanup='publisher_expiry')
        previous.tick([self.task], now=120)
        index = json.loads(self.index.read_text())
        index['tasks'][0].pop('cleanup')
        index['tasks'][0].pop('expires_at')
        atomic_json(self.index, index)
        manifest = self.directory / 'manifest.json'
        task = json.loads(manifest.read_text())
        task.pop('cleanup')
        atomic_json(manifest, task)
        first, = self.receive_at(121)
        self.assertEqual(first['status'], 'task_archived')
        self.assertFalse(self.receipt.exists())
        original = self.archive.entries()[0]
        self.publisher.tick([], now=122)
        self.assertEqual(self.receive_at(123), [])
        self.assertFalse(self.receipt.exists())
        due = 120 + RETENTION
        self.receive_at(due)
        current = self.archive.entries()[0]
        self.assertEqual((current.path, current.stamp), (original.path, original.stamp))
        self.assertTrue(self.receipt.exists())
        self.publisher.tick([], now=due + 1)
        self.receive_at(due + 1)
        self.assertFalse(self.directory.exists())
        self.assertTrue(current.available())

    def test_explicit_publisher_cleanup_still_expires_without_a_receiver(self):
        self.log.write_text('expires\n')
        self.task.update(status='complete', end_time=120)
        publisher = self.new_publisher(cleanup='publisher_expiry')
        publisher.tick([self.task], now=120)
        self.assertEqual(self.receive_at(121), [])
        self.assertEqual(publisher.tick([], now=120 + RETENTION)['tasks'], [])
        self.assertFalse(self.directory.exists())

    def test_late_completion_and_output_require_a_new_archive_receipt(self):
        database = self.root / 'tasks.sqlite'
        runtime = self.root / 'runtime'
        _create_database(database, [('run', 'train.py', 'python train.py', 100, 'error', 'bash',
                                     None, 100, 120, 1, None, None)])
        repository = TaskMonitorRepository(database, runtime)
        publisher_config = Config(True, 'publisher', self.share, self.publisher.private.parent,
                                  self.config.results, source_host=self.server)

        def publish_at(now):
            with (patch('src.ops.tasks.remote.settings', return_value=(publisher_config, True)),
                  patch('src.ops.tasks.remote.TaskRecords', return_value=repository),
                  patch('src.ops.tasks.patch_progress.publish'),
                  patch('src.ops.tasks.remote.time.time', return_value=now)):
                self.assertEqual(publish_once(), 0)

        publish_at(120)
        due = 120 + RETENTION
        self.assertEqual(self.receive_at(due)[0]['status'], 'task_archived')
        old_receipt = json.loads(self.receipt.read_text())
        # The correction retains the old end_time, outside the incremental sample.
        self.publisher.tick([], now=due - 1)
        self.log.write_text('late final output\n')
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("UPDATE task_records SET status='complete', exit_code=0 WHERE task_id='run'")
            db.execute("INSERT INTO task_exit_files (task_id, file_path) VALUES ('run', ?)", (str(self.log),))

        publish_at(due + 1)
        self.assertTrue(self.directory.exists())
        self.assertFalse(self.release.exists())
        self.assertEqual(self.receive_at(due + 1), [])
        self.assertEqual(json.loads(self.receipt.read_text()), old_receipt)

        # Output appended to the same file must also invalidate the earlier manifest.
        with self.log.open('a') as stream:
            stream.write('last line\n')
        publish_at(due + 2)
        revised_due = due + 2 + RETENTION
        self.assertEqual(self.receive_at(revised_due - 1), [])
        publish_at(revised_due)
        self.assertFalse(self.release.exists())
        self.assertEqual(self.receive_at(revised_due)[0]['status'], 'task_archived')
        self.assertNotEqual(json.loads(self.receipt.read_text()), old_receipt)
        publish_at(revised_due + 1)
        self.assertEqual(self.receive_at(revised_due + 1)[0]['status'], 'task_released')
        self.assertFalse(self.directory.exists())
        center = TaskCenter(repository, self.share, local_host='mac', archive=self.archive)
        args = dict(host=task_key(self.server), task='run')
        self.assertEqual(center.remote_detail(args)['status'], 'complete')
        self.assertEqual(center.remote_output(args, 'text')['content'], self.log.read_text().rstrip())
        entry, = self.archive.entries()
        with ZipFile(entry.path) as archive:
            manifest = json.loads(archive.read('manifest.json'))
            self.assertFalse(manifest['gap'])
            self.assertEqual(b''.join(archive.read(part['file']) for part in manifest['segments']),
                             self.log.read_bytes())

    def test_finished_filters_and_grouping_use_archived_metadata_without_opening_zips(self):
        parent_id = 'managed:scheduler:restart'
        child_id = '4_train/2_schedule_model.py@101'
        older_id = '4_train/2_schedule_model.py@50'
        self.log.write_text('  --> Model Name : astgnn_15m\n  --> Resuming : True\n' + 'Training line\n' * 5500)
        earlier = self.root / 'earlier.md'
        earlier.write_text('  --> Model Name : astgnn_15m\n  --> Resuming : False\n')
        tasks = [
            dict(self.task, task_id=older_id, script='2_schedule_model.py', status='paused',
                 start_time=50, end_time=80, log=str(earlier)),
            dict(self.task, task_id=child_id, script='2_schedule_model.py', status='complete', end_time=120),
            dict(self.task, task_id=parent_id, script='scheduled', status='complete',
                 end_time=120, log=None, linked_ids=[child_id]),
        ]
        self.publisher.tick(tasks, now=120)
        due = 120 + RETENTION
        self.assertEqual(len(self.receive_at(due)), 3)

        center = TaskCenter(TaskMonitorRepository(self.root / 'empty.sqlite', self.root / 'runtime'))
        host = task_key(self.server)
        query = dict(window='history', computer=host, script='astgnn_15m')
        with (patch.object(Config, 'load', return_value=self.config),
              patch.object(ZipFile, 'open', side_effect=AssertionError('List should use the index'))):
            result = center.combined_list('finished', query)
        self.assertEqual([row['task_id'] for row in result['tasks']], [parent_id, older_id])
        self.publisher.tick([], now=due + 1)
        self.receive_at(due + 1)
        self.index.unlink()
        with patch.object(ZipFile, 'open', side_effect=AssertionError('List should use the index')):
            result = center.combined_list('finished', dict(query, keywords='["schedule_model"]'))
        first, older = result['tasks']
        self.assertEqual([first['display_name'], older['display_name']], ['astgnn_15m', 'astgnn_15m - 1'])
        self.assertEqual([part['task_id'] for part in first['parts']], [parent_id, child_id])
        self.assertEqual(result['servers'][0]['sample_status'], '')
        self.assertEqual(center.combined_list('finished', dict(query, ended_from='110'))['total'], 1)
        self.assertEqual(center.combined_list('finished', dict(query, window='last_week'))['total'], 0)
        args = dict(host=host, task=child_id)
        tail = center.remote_output(args, 'text')
        offset = tail['start']
        assert isinstance(offset, int)
        self.assertGreater(offset, 0)
        head = center.remote_output(dict(args, before=str(offset)), 'text')['content']
        assert isinstance(head, str)
        self.assertIn('astgnn_15m', head)
