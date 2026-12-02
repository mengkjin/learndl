"""Permanent remote output through the normal receiver and Task Center APIs."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from src.api.task_monitor.core import TaskMonitorRepository
from src.api.task_monitor.remote_archive import TaskArchive
from src.api.task_monitor.remote_transport import Publisher, RETENTION, handoff_path, task_key
from src.api.task_monitor.web_api import TaskCenter
from src.automation.artifact_exchange.core import Config, receive
from src.shared.file_ops import atomic_json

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
        with patch('src.api.task_monitor.remote_archive.time', return_value=now):
            return receive(self.config)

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
        with patch('src.api.task_monitor.remote_archive._write_archive', side_effect=OSError('disk full')):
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

        with patch('src.api.task_monitor.remote_transport.atomic_json', side_effect=interrupt):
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
            result = center.combined_list('finished', dict(query, keywords='["schedule_mode"]'))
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
