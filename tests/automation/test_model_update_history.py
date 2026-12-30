"""Check host-aware model update history and read-only mail classification."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src.api.learndl_monitor import artifact_library
from src.api.task_monitor import model_update_history as cli
from src.ops.artifact_exchange.core import archive_target
from src.ops.scheduling.run_store import RunStore
from src.ops.tasks import model_update_history as history
from src.proj import Logger, PATH
from src.shared.artifact_config import Config
from src.shared.model_update_activity import MODEL_UPDATE, MODEL_UPDATE_COMMAND


class ModelUpdateHistoryTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.config = Config(role='publisher', source_host='server', state=self.root / 'state',
                             shared_root=self.root / 'shared', results=self.root / 'results')
        self.enterContext(patch.object(PATH, 'runtime', self.root / 'runtime'))
        self.enterContext(patch.object(PATH, 'email_outbox', self.root / 'outbox'))
        self.database = PATH.runtime / 'scheduling/runs.sqlite'
        self.index = self.config.state / 'model_update_history.json'
        self.library = artifact_library.Library('mail_archive', self.config, self.root / 'console')
        self.run_id = 'c' * 32
        self.task = 'managed:scheduler:' + self.run_id
        self.notification = f'watchdog-event:{self.run_id}:finished'
        self.mail = dict(notification_id=self.notification, host='server', subject='Update',
                         created_at='2026-05-03T00:00:00Z', attachments=[])

    def snapshot(self):
        return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in self.root.rglob('*') if p.is_file()}

    def retain(self):
        folder = PATH.email_outbox / '.notifications' / sha256(self.notification.encode()).hexdigest()
        folder.mkdir(parents=True)
        (folder / 'notification.json').write_text(json.dumps(self.mail))
        (folder / 'message.eml').write_bytes(b'Subject: Update\r\n\r\nBody')

    def packet(self, phase):
        path = self.config.shared_root / 'runtime/server/index.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        task = dict(cmd=MODEL_UPDATE_COMMAND, phase=phase, task_id=self.task)
        path.write_text(json.dumps(dict(host='server', tasks=[task])))
        return path

    def test_publisher_queries_once_even_when_empty_and_refreshes_next_request(self):
        self.retain()
        with patch.object(artifact_library, 'task_index', wraps=history.task_index) as query:
            before = self.snapshot()
            self.assertEqual(self.library.listing(), [])
            query.assert_called_once()
            self.assertEqual(self.snapshot(), before)
            RunStore(self.database).put(dict(id=self.run_id, owner='idle_worklist', task_kind=MODEL_UPDATE,
                                             phase='complete'))
            before = self.snapshot()
            mail, = self.library.listing()
            self.assertEqual(query.call_count, 2)
            self.assertEqual((mail['mail_type'], mail['activity_status']), (MODEL_UPDATE, 'success'))
            self.assertTrue(mail['publisher_copy'] and mail['readonly'])
            self.assertEqual(self.snapshot(), before)
            self.assertEqual(len(self.library.rows()), 1)
            self.assertEqual(query.call_count, 3)

    def test_receiver_lists_only_receipted_mail_without_creating_state(self):
        self.config.role = 'receiver'
        self.packet('error')
        identifier = 'b' * 32
        created = '20260301T000000000000Z'
        manifest = dict(id=identifier, schema_version=2, category='mail_archive', host='server',
                        host_dir='server', experiment='mail', experiment_dir='mail', created_at=created,
                        batch=f'{created}__{identifier}', files=[{'path': 'mail/mail.json'}])
        root = archive_target(manifest, self.config)
        (root / 'mail').mkdir(parents=True)
        (root / 'source.json').write_text(json.dumps(manifest))
        (root / 'mail/mail.json').write_text(json.dumps(self.mail))
        self.assertEqual(self.library.listing(), [])
        receipt = self.config.state / 'received' / f'{identifier}.json'
        receipt.parent.mkdir(parents=True)
        receipt.write_text('{}')
        before = self.snapshot()
        with (patch.object(artifact_library, 'task_index', wraps=history.task_index) as query,
              patch.object(artifact_library, 'publisher_mail', side_effect=AssertionError)):
            mail, = self.library.listing()
            query.assert_called_once()
        self.assertEqual((mail['mail_type'], mail['activity_status']), (MODEL_UPDATE, 'error'))
        self.assertEqual(self.snapshot(), before)

    def test_cli_preserves_conflicts_and_only_apply_persists(self):
        self.retain()
        RunStore(self.database).put(dict(id=self.run_id, owner='idle_worklist', task_kind='maintenance_resume',
                                         training_priority='non_production', phase='complete'))
        packet = self.packet('failed')
        before = self.snapshot()
        with patch.object(Config, 'load', return_value=self.config), patch.object(Logger, 'stdout') as output:
            cli.main([])
            self.assertEqual(json.loads(output.call_args.args[0]), dict(
                mode='preview', tasks=0, task_conflicts=1, mail={'conflict': 1}))
            self.assertEqual(self.snapshot(), before)
            cli.main(['--apply'])
            self.assertEqual(json.loads(self.index.read_text()), [['server', self.task, 'conflict']])
            before = self.snapshot()
            cli.main(['--apply'])
            self.assertEqual(self.snapshot(), before)
            packet.unlink()
            cli.main(['--apply'])
            self.assertEqual(json.loads(output.call_args.args[0]), dict(
                mode='apply', tasks=1, task_conflicts=0, mail={'matched': 1}))
            self.database.unlink()
            self.assertEqual(history.task_index(self.config, PATH.runtime), {('server', self.task): 'success'})

    def test_invalid_runtime_does_not_overwrite_history(self):
        self.database.parent.mkdir(parents=True)
        self.database.write_bytes(b'invalid database')
        before = self.snapshot()
        with self.assertRaises(sqlite3.DatabaseError):
            history.review_history(self.config, PATH.runtime, PATH.email_outbox, apply=True)
        self.assertEqual(self.snapshot(), before)

    def test_history_does_not_load_either_web_app(self):
        subprocess.run([sys.executable, '-B', '-c', """
import sys
from src.ops.tasks import model_update_history
assert not any(name.startswith('src.api.') for name in sys.modules)
"""], cwd=Path(__file__).resolve().parents[2], check=True, timeout=30)
