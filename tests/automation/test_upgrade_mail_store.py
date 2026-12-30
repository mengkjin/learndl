"""Exercise upgrade mail handoff without starting Git or migration workers."""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from src.ops.scheduling import install_check, upgrade_mail_store, upgrade_notifications

__all__ = ['UpgradeMailStoreTest']


class UpgradeMailStoreTest(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory())).resolve() / 'scheduling'
        self.enterContext(patch.object(upgrade_mail_store, 'runtime_dir', return_value=self.directory))

    def test_cold_delivery_does_not_import_the_workers(self):
        subprocess.run([sys.executable, '-B', '-c', """
from pathlib import Path
import sys
from unittest.mock import Mock, patch
from src.ops.scheduling import install_check, upgrade_mail_store, upgrade_notifications

directory = Path(sys.argv[1])
with patch.object(upgrade_mail_store, 'runtime_dir', return_value=directory):
    assert upgrade_mail_store.version_failure_mail_status('missing') == 'unavailable'
    assert not directory.exists()
    sender = Mock()
    assert upgrade_notifications.deliver_update_emails(sender)
    sender.assert_not_called()
assert 'src.ops.scheduling.git_update' not in sys.modules
assert 'src.ops.version_patch' not in sys.modules
assert 'src.ops.scheduling.desktop_upgrade' not in sys.modules
""", str(self.directory)], cwd=Path(__file__).resolve().parents[2], check=True, timeout=30)

    def test_existing_delivery_retries_with_same_id_and_retained_archive(self):
        self.directory.mkdir()
        path = self.directory / 'runs.sqlite'
        packet = json.dumps(dict(host='local', repository='checkout', before='first', after='second',
                                 updated_at='fixed', archive_retained=True))
        with closing(sqlite3.connect(path)) as db, db:
            db.execute('CREATE TABLE git_update_mail (id TEXT PRIMARY KEY, data TEXT NOT NULL, '
                       'sent INTEGER NOT NULL DEFAULT 0)')
            db.execute('INSERT INTO git_update_mail VALUES (?,?,0)', ('retry', packet))
            db.execute('INSERT INTO git_update_mail VALUES (?,?,1)', ('done', packet))

        sender = Mock(side_effect=[TimeoutError, True])
        self.assertFalse(upgrade_notifications.deliver_update_emails(sender))
        store = upgrade_mail_store.UpgradeMailStore()
        store.enqueue('retry', '{}')
        self.assertEqual(store.pending(None), [('retry', packet)])
        self.assertTrue(upgrade_notifications.deliver_update_emails(sender))
        self.assertTrue(upgrade_notifications.deliver_update_emails(sender))
        self.assertEqual(sender.call_count, 2)
        self.assertEqual(sender.call_args_list[0], sender.call_args_list[1])
        self.assertEqual(sender.call_args.kwargs['delivery_id'], 'git-update:retry')
        self.assertTrue(sender.call_args.kwargs['already_retained'])
        with closing(sqlite3.connect(path)) as db:
            self.assertEqual(db.execute('SELECT data,sent FROM git_update_mail').fetchall(), [(packet, 1)] * 2)

    def test_installation_episode_and_notice_commit_together(self):
        location = {'host': 'test', 'config_dir': 'fixture'}
        with (patch.object(install_check, 'runtime_dir', return_value=self.directory),
              patch.object(install_check, 'installed_config', return_value=None),
              patch.object(install_check.subprocess, 'run', return_value=Mock(stdout='head'))):
            with (patch.object(upgrade_mail_store.UpgradeMailStore, 'insert', side_effect=sqlite3.OperationalError),
                  self.assertRaises(sqlite3.OperationalError)):
                install_check.notify('installation required', {}, location)
            store = upgrade_mail_store.UpgradeMailStore()
            with store.connect() as db:
                self.assertIsNone(db.execute('SELECT digest FROM installation_check_state').fetchone())
            self.assertEqual(store.pending(None), [])
            self.assertFalse((self.directory / 'installation-check.json').exists())
            install_check.notify('installation required', {}, location)
            install_check.notify('installation required', {}, location)
            rows = store.pending(None)
            self.assertEqual(len(rows), 1)
            self.assertEqual(json.loads((self.directory / 'installation-check.json').read_text())['notice_id'],
                             rows[0][0])
