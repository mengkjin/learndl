"""Round trips from server mail producers to the local archive without live SMTP."""
from __future__ import annotations

__all__ = ['MailNotificationTest']

import errno
import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, Mock, patch

from src.api.learndl_monitor.artifact_library import Library
from src.ops import watchdog
from src.ops.artifact_exchange import core, mail_spool
from src.ops.artifact_exchange.receiver import receive
from src.shared.artifact_config import Config
from src.proj.util.web import mail_notifications
from src.proj.util.script.task_context import CURRENT_TASK, TaskOwner
from src.ops.tasks.autorun import AutoRunTask
from src.ops.tasks.database import TaskDatabase
from src.ops.tasks.script_tool import ScriptTool
from src.proj.util.script import task_journal
from src.proj.util.web import emailer
from src.proj.util.web.emailer import Email
from src.proj.util.web.task_mail import TaskResultMail, retry_delivery


class MailNotificationTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(TaskDatabase, 'get_db_path', return_value=self.root / 'tasks.db'))
        self.enterContext(patch.object(task_journal, 'PATH', SimpleNamespace(runtime=self.root / 'runtime')))
        self.outbox = self.root / 'email_outbox'
        self.share = self.root / 'share'
        self.share.mkdir()
        (self.share / '.stfolder').mkdir()
        self.pub = Config(True, 'publisher', self.share, self.root / 'pub', self.root / 'server',
                               source_host='server')
        self.rec = Config(True, 'receiver', self.share, self.root / 'rec', self.root / 'local',
                               source_host='local')
        self.enterContext(patch.object(Config, 'load', return_value=self.pub))
        self.enterContext(patch.object(emailer, 'PATH', SimpleNamespace(email_outbox=self.outbox)))
        self.enterContext(patch('src.proj.env.MACHINE.emailable', True))
        self.enterContext(patch.object(Email, 'sender', 'auto@example.test'))
        self.smtp = self.enterContext(patch.object(Email, '_deliver'))
        self.enterContext(patch.object(watchdog, 'PATH', SimpleNamespace(email_outbox=self.outbox)))

    def records(self):
        return sorted((self.outbox / '.notifications').glob('*/notification.json'))

    def received(self):
        receive(self.rec)
        return list(Library('mail_archive', self.rec, self.root / 'library').rows().values())

    def run_archive_worker(self):
        stats = watchdog._run_email_outbox(Mock()).stats['mail_archive']
        assert isinstance(stats, dict)
        return stats

    def test_standalone_disabled_smtp_produces_an_archive_without_loading_workers(self):
        config = self.root / 'publisher.json'
        config.write_text(json.dumps({
            'enabled': True, 'role': 'publisher', 'source_host': self.pub.source_host,
            'shared_root': str(self.share), 'state': str(self.pub.state), 'results': str(self.pub.results),
        }))
        subprocess.run([sys.executable, '-B', '-c', """
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from src.proj.util.web import emailer
from src.proj.util.web.task_mail import TaskResultMail

folder = Path(sys.argv[1])
with patch('src.proj.env.MACHINE.emailable', False), patch.object(emailer.Email, '_deliver') as smtp:
    emailer.PATH = SimpleNamespace(email_outbox=folder)
    assert TaskResultMail(folder / 'parts')('standalone', 'report')
    assert not emailer.Email.send('disabled', mail_sync=False)
    smtp.assert_not_called()
assert not any(name.startswith(('src.ops.', 'src.api.')) for name in sys.modules)
""", str(self.outbox)], cwd=Path(__file__).resolve().parents[2], timeout=45, check=True,
                       env=dict(os.environ, LEARNDL_ARTIFACT_CONFIG=str(config)))
        record, = self.records()
        self.assertEqual(json.loads(record.read_text())['smtp_status'], 'disabled')
        self.assertEqual(mail_spool.deliver_pending(self.outbox)['published'], 1)
        row, = self.received()
        self.assertIn('standalone', row['label'])

    def test_pre_split_mime_receipt_keeps_original_smtp_and_publication_decisions(self):
        identity = 'historical-notice'
        folder = self.outbox / '.notifications' / sha256(identity.encode()).hexdigest()
        folder.mkdir(parents=True)
        raw = b'Subject: Historical report\r\nContent-Type: text/plain\r\n\r\nOriginal bytes\r\n'
        (folder / 'message.eml').write_bytes(raw)
        (folder / 'notification.json').write_text(json.dumps({
            'notification_id': identity, 'created_at': '2025-02-03T04:05:06+00:00',
            'task': 'nightly_maintenance', 'status': 'Success', 'sync': True, 'originals': [],
            'volumes': [], 'smtp_status': 'disabled', 'message_sha256': sha256(raw).hexdigest(),
            'fingerprint': 'legacy',
        }))
        self.assertTrue(Email.send('New subject', delivery_id=identity, archive_only=True))
        self.smtp.assert_not_called()
        self.assertEqual(mail_spool.deliver_pending(self.outbox)['published'], 1)
        self.assertEqual(mail_spool.deliver_pending(self.outbox)['published'], 0)
        row, = self.received()
        self.assertEqual(row['metadata']['smtp_status'], 'disabled')
        self.assertIn('Historical report', row['label'])
        self.assertEqual((folder / 'message.eml').read_bytes(), raw)

    def test_retained_attachment_matches_mime_or_frozen_original(self):
        revision = self.root / 'revision.zip'
        revision.write_bytes(b'revision attachment')
        checksum = sha256(revision.read_bytes()).hexdigest()
        message = Email.message('Revision', attachments=[revision], local_only=True)
        notice = mail_notifications.retain(self.outbox, message, notification_id='revision-mime')
        self.assertEqual(notice, 'revision-mime')
        self.assertTrue(mail_notifications.retained_attachment(self.outbox, 'revision-mime', checksum))
        self.assertFalse(mail_notifications.retained_attachment(self.outbox, 'revision-mime', '0' * 64))
        self.assertFalse(mail_notifications.retained_attachment(self.outbox, 'interrupted-task', checksum))
        record, = self.records()
        (record.parent / 'message.eml').unlink()
        self.assertFalse(mail_notifications.retained_attachment(self.outbox, 'revision-mime', checksum))
        (record.parent / 'published.json').write_text('{}')
        with self.assertRaises(FileNotFoundError):
            mail_notifications.retained_attachment(self.outbox, 'revision-mime', checksum)
        (record.parent / 'published.json').unlink()
        (record.parent / 'smtp.json').write_text('{"status":"sent"}')
        record.unlink()
        with self.assertRaises(ValueError):
            mail_notifications.retained_attachment(self.outbox, 'revision-mime', checksum)

        owner = SimpleNamespace(task_name='daily_update', execution_status='Success', kwargs={},
                                init_time=datetime.now(), source='test', _mail_original=[(revision.name, revision)])
        token = CURRENT_TASK.set(cast(TaskOwner, owner))
        try:
            notice = mail_notifications.retain(self.outbox, Email.message('Frozen', local_only=True),
                                       notification_id='revision-original', main_task=True)
        finally:
            CURRENT_TASK.reset(token)
        self.assertEqual(notice, 'revision-original')
        self.assertTrue(mail_notifications.retained_attachment(self.outbox, 'revision-original', checksum))

    def test_git_archive_before_patch_is_independent_of_smtp_retry(self):
        from src.ops.scheduling import upgrade_mail_store, upgrade_notifications

        result = dict(before='a' * 40, after='b' * 40, changed_files=['worker.py'])
        with (
            patch.object(upgrade_mail_store, 'runtime_dir', return_value=self.root / 'runtime'),
            patch('src.proj.PATH', SimpleNamespace(email_outbox=self.outbox)),
            patch.object(Email, 'recipient', return_value='ops@example.test'),
        ):
            key = upgrade_notifications.queue_update_email(result, self.root)
            Email.archive_only('Unrelated notice', 'regular worker will publish this')
            for _ in range(2):
                upgrade_notifications.publish_verified_update(self.root, result, result['after'])
            self.smtp.assert_not_called()
            item, = self.received()
            self.assertEqual(item['metadata']['notification_id'], 'git-update:' + key)
            with patch.object(Email, 'retain_notification', side_effect=AssertionError('duplicate retention')):
                self.smtp.side_effect = [OSError('offline'), None]
                self.assertFalse(upgrade_notifications.deliver_update_emails(Email.send, notice_id=key))
                with patch('time.time', return_value=4e9):
                    self.assertTrue(upgrade_notifications.deliver_update_emails(Email.send, notice_id=key))
            self.assertEqual(self.smtp.call_count, 2)
            self.assertEqual(len(self.records()), 2)

    def test_clean_git_publish_and_patch_success_only_archive(self):
        from src.ops.scheduling import upgrade_mail_store, upgrade_notifications

        with (patch.object(upgrade_mail_store, 'runtime_dir', return_value=self.root / 'runtime'),
              patch('src.proj.PATH', SimpleNamespace(email_outbox=self.outbox))):
            result = dict(before='a' * 40, after='b' * 40, follow_up=['Watchdog installation: current'])
            key = upgrade_notifications.queue_update_email(result, self.root)
            upgrade_notifications.publish_verified_update(self.root, result, result['after'])
            item, = self.received()
            self.assertEqual(item['metadata']['smtp_status'], 'disabled')
            self.assertTrue(upgrade_notifications.deliver_update_emails(Email.send, notice_id=key))
            success = dict(kind='version_patch_success', patches=['a'], host='server', commit_hash='head',
                           finished_at=1, source_version='1', target_version='2', attempts_dir='attempts')
            with upgrade_mail_store.UpgradeMailStore().connect() as db:
                db.execute('INSERT INTO git_update_mail VALUES (?,?,0)', ('success', json.dumps(success)))
            self.assertTrue(upgrade_notifications.deliver_update_emails(Email.send, notice_id='success'))
            self.smtp.assert_not_called()
            for index, follow_up in enumerate([['Watchdog installation: authorization required'],
                                               ['dependency change', 'Watchdog installation: current']]):
                key = upgrade_notifications.queue_update_email(dict(result, after=str(index) * 40, follow_up=follow_up), self.root)
                self.assertTrue(upgrade_notifications.deliver_update_emails(Email.send, notice_id=key))
            self.assertEqual(self.smtp.call_count, 2)
            self.assertEqual(len(self.records()), 4)

    def test_policy_uses_actual_task_result_and_keeps_original_attachments(self):
        report = self.root / 'result.html'
        report.write_bytes(b'task html')
        original = self.root / 'analysis.csv'
        original.write_bytes(b'original analysis')
        for index, (task_name, status, recipient, archive) in enumerate([
            ('train_schedule_model', 'Success', None, True),
            ('resume_testing', 'Success', None, True),
            ('train_rl_experiment', 'Success', None, True),
            ('production_model_update', 'Success', None, True),
            ('train_schedule_model', 'Error', None, False),
            ('train_rl_experiment', 'Success', 'external@example.test', False),
            ('daily_update', 'Success', None, False),
            ('weekly_update', 'Success', None, False),
            ('new_script', 'Success', None, False),
        ]):
            task = AutoRunTask(task_name, email=True, email_recipient=recipient)
            task.status = status
            task.end_time = datetime.now()
            task.task_run_id = f'task-{index}'
            task.exit_message = 'result summary'
            task.exit_files = [report]
            setattr(task, '_mail_original', [(original.name, original)])
            if task_name == 'train_rl_experiment' and archive:
                task.email_sender = Mock(side_effect=AssertionError('custom SMTP should be bypassed'))
            token = CURRENT_TASK.set(task)
            try:
                with patch('src.ops.scheduling.run_store.record_script_email') as receipt:
                    task.send_email()
                self.assertEqual(receipt.called, not archive)
                self.assertEqual(self.smtp.called, not archive)
                self.smtp.reset_mock()
            finally:
                CURRENT_TASK.reset(token)
        self.assertEqual(self.run_archive_worker()['published'], 9)
        rows = self.received()
        self.assertEqual(len(rows), 9)
        for row in rows:
            metadata = row['metadata']
            self.assertEqual(metadata['notification_id'], metadata['task_run_id'])
            self.assertEqual({path.read_bytes() for _, path in row['files'][2:]}, {b'task html', b'original analysis'})
            self.assertIn('result summary', row['files'][0][1].read_text())
        self.assertEqual(sum(row['metadata']['smtp_status'] == 'disabled' for row in rows), 4)

    def test_scheduler_archive_failure_retries_and_abnormal_finish_still_sends(self):
        from src.ops.scheduling import run_notifications, run_store

        store = run_store.RunStore(self.root / 'runs.sqlite')
        run = dict(id='legacy', task='sample', owner='idle_worklist', phase='running',
                   started_at=1, timeout_seconds=None)
        store.put(run)
        store.event(run, 'started', 'started')
        with (patch('src.ops.tasks.task.TaskDatabase'), patch('src.ops.scheduling.idle_queue.settings', return_value={}),
              patch('src.ops.scheduling.recovery.recovery_plan', return_value={})):
            with patch.object(Email, 'retain_notification', return_value=None):
                self.assertFalse(run_notifications.deliver_timeout_events(Email.send, store))
            self.assertTrue(run_notifications.deliver_timeout_events(Email.send, store))
            self.assertTrue(run_notifications.deliver_timeout_events(Email.send, store))
            for kind in ('production_waiting', 'production_training'):
                store.event(run, kind, kind)
            complete = dict(run, phase='complete', returncode=0)
            store.put(complete)
            store.event(complete, 'finished', 'done')
            self.assertTrue(run_notifications.deliver_timeout_events(Email.send, store))
            self.smtp.assert_not_called()
            self.assertFalse(Email._pending_outbox())
            self.assertEqual(len(self.records()), 4)
            failed = dict(run, id='failure', phase='error', returncode=1)
            store.put(failed)
            store.event(failed, 'finished', 'error')
            store.event(run, 'production_finished', 'batch summary')
            self.assertTrue(run_notifications.deliver_timeout_events(Email.send, store))
            self.assertEqual(self.smtp.call_count, 2)
            self.assertEqual(self.run_archive_worker()['published'], 6)

    def test_existing_smtp_intent_survives_archive_only_change(self):
        self.assertTrue(Email.retain_notification(Email.message('Original', 'First'), notification_id='prior'))
        self.assertTrue(Email.send('Rebuilt', 'Later', delivery_id='prior', queue_on_failure=False, archive_only=True))
        self.smtp.assert_called_once()
        self.assertEqual(self.run_archive_worker()['published'], 1)
        item, = self.received()
        self.assertIn('Original', item['label'])
        self.assertEqual(item['metadata']['smtp_status'], 'sent')

    def test_model_update_batches_installation_and_operator_stop(self):
        from src.ops.scheduling import install_request, model_update_notifications, run_notifications, run_store

        store = run_store.RunStore(self.root / 'runs.sqlite')
        config = dict(id='update', task='test', owner='idle_worklist', task_kind='non_production_model_update',
                      model_update_work_id='work', phase='complete', finished_at=1)
        model_update_notifications.finish(store, config, {'script_outcome': 'success'}, 'done')
        model_update_notifications.scan_finished(store)
        model_update_notifications.record_input_issues(store, {
            'model': 'test', 'build': 'different', 'input_issues': [{'code': 'missing_source'}]})
        log = self.root / 'stopped.log'
        log.write_text('shutdown')
        store.event(dict(id='stop', task='test', finished_at=1, pid=123,
                         operator_crash_logs={'test': [str(log)]}), run_store.OPERATOR_STOP_EVENT, 'stopped')
        self.assertTrue(run_notifications.deliver_timeout_events(Email.send, store))
        with patch.object(install_request, 'directory', return_value=self.root / 'installation'):
            for phase in ('success', 'failed'):
                install_request.save({'id': phase, 'phase': phase})
                self.assertTrue(install_request.deliver(Email.send))
                self.assertTrue(install_request.current()['notified'])
        self.assertEqual(self.smtp.call_count, 2)
        self.assertEqual(self.run_archive_worker()['published'], 5)
        rows = self.received()
        stopped, = [row for row in rows if 'Stopped by operator' in row['label']]
        self.assertEqual(stopped['files'][2][1].read_text(), 'shutdown')
        self.assertEqual(stopped['metadata']['smtp_status'], 'disabled')
        updates = {m['status']: m['smtp_status'] for m in (row['metadata'] for row in rows)
                   if m['task'] == 'non_production_model_update'}
        self.assertEqual(updates, {'success': 'disabled', 'error': 'sent'})

    def test_autofix_failure_retains_original_and_worker_recovers_after_publisher_failure(self):
        original = self.root / 'report.pdf'
        original.write_bytes(b'original attachment')
        owner = SimpleNamespace(task_name='autofix_task', execution_status='Error', kwargs={},
                                init_time=datetime.now(), source='autofix', _mail_original=[('report.pdf', original)])
        token = CURRENT_TASK.set(cast(TaskOwner, owner))
        connection = OSError('SMTP offline')
        self.smtp.side_effect = connection
        try:
            with patch.dict(os.environ, {'LEARNDL_AUTOFIX_ID': 'autofix-run'}):
                for _ in range(2):
                    self.assertFalse(Email.send('Repair result', 'Repair failed', 'ops@example.test',
                                                queue_on_failure=False, archive_task=True, delivery_id='repair:1'))
                self.assertEqual(mail_spool.deliver_pending(self.outbox)['published'], 0)
        finally:
            CURRENT_TASK.reset(token)
        self.assertEqual(len(self.records()), 1)
        original.unlink()
        (self.share / '.stfolder').rmdir()
        stats = self.run_archive_worker()
        self.assertEqual(stats['pending'], 1)
        self.assertIn('marker', stats['error'])
        ledger, = self.pub.state.glob('outbox/*/delivery.json')
        package = json.loads(ledger.read_text())['id']
        (self.share / '.stfolder').mkdir()
        with patch('src.ops.artifact_exchange.mail_spool.time.time', return_value=4e9), \
                patch('src.proj.env.MACHINE.emailable', False):
            stats = self.run_archive_worker()
        self.assertEqual(stats['published'], 1)
        self.assertEqual(json.loads(ledger.read_text())['id'], package)
        item, = self.received()
        self.assertEqual(item['metadata']['status'], 'Error')
        self.assertEqual(item['metadata']['notification_id'], 'repair:1')
        self.assertEqual(item['files'][2][1].read_bytes(), b'original attachment')

    def test_committed_package_replayed_after_receipt_failure_and_receive_is_idempotent(self):
        self.assertTrue(Email.send('日常更新', '完成', 'ops@example.test'))
        with core.locked(self.pub, 'mail-notifications'):
            self.assertIsNotNone(mail_spool.deliver_pending(self.outbox)['error'])
        save = mail_spool.atomic_json

        def fail_receipt(path, data):
            if path.name == 'published.json':
                raise OSError(errno.EIO, 'receipt write interrupted')
            save(path, data)

        with patch.object(mail_spool, 'atomic_json', side_effect=fail_receipt):
            self.assertEqual(mail_spool.deliver_pending(self.outbox)['published'], 0)
        archive, = self.pub.inbox.glob('*/*/*.zip')
        saved = archive.read_bytes()
        item, = self.received()
        with patch('src.ops.artifact_exchange.mail_spool.time.time', return_value=4e9):
            self.assertEqual(mail_spool.deliver_pending(self.outbox)['published'], 1)
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(saved)
        replay, = self.received()
        self.assertIn('日常更新', replay['label'])
        self.assertEqual(item['id'], replay['id'])
        self.smtp.assert_called_once()

    def test_failed_package_does_not_starve_later_notifications(self):
        self.assertTrue(Email.send('Older', 'Done'))
        record, = self.records()
        (record.parent / 'message.eml').write_bytes(b'corrupt')
        self.assertEqual(mail_spool.deliver_pending(self.outbox, max_messages=1)['pending'], 1)
        self.assertTrue(Email.send('Newer', 'Done'))
        with patch.object(mail_spool.time, 'time', return_value=4e9):
            stats = mail_spool.deliver_pending(self.outbox, max_messages=1)
        self.assertEqual((stats['pending'], stats['published']), (1, 1))
        row, = self.received()
        self.assertIn('Newer', row['label'])

    def test_direct_queue_and_queue_warning_and_recovery(self):
        with Email._outbox_lock() as locked:
            self.assertTrue(locked)
            queue = Email._queue()
            queue.notice('batch', subject='Bad SMTP recipient', size=1, status='isolated')
            from src.shared.file_ops import atomic_json

            atomic_json(self.outbox / '.transport.json', {'next_retry_at': 4e9})
        self.assertTrue(Email.enqueue_once('Nightly checkpoint', 'Complete', delivery_id='checkpoint'))
        self.assertTrue(Email.enqueue_once('Nightly checkpoint', 'Complete', delivery_id='checkpoint'))
        self.assertEqual(self.run_archive_worker()['published'], 2)
        self.smtp.assert_not_called()
        self.assertEqual(len(self.received()), 2)
        (self.outbox / '.transport.json').unlink()
        Email.retry_pending()
        queue.resolved('batch', 'accepted')
        receipt = self.outbox / '.notice_delivery.json'
        state = json.loads(receipt.read_text())
        state['finished_at'] = 0
        receipt.write_text(json.dumps(state))
        Email.retry_pending()
        self.assertEqual(mail_spool.deliver_pending(self.outbox)['published'], 1)
        self.assertEqual(len(self.received()), 3)
        self.assertEqual(self.smtp.call_count, 3)

    def test_watchdog_freezes_the_first_batch_and_queues_new_failure(self):
        path = self.root / 'watchdog.json'
        repository = Mock()
        calls = []
        smtp = Mock(side_effect=[False, True, True])

        def sender(title, body, **kwargs):
            calls.append((title, body, kwargs['delivery_id']))
            return smtp()

        def deliver(failures):
            state = watchdog._load_state(path)
            return watchdog._deliver_alerts(task_db=repository, state=state, unit_failures=failures,
                                            state_path=path, email_sender=sender)

        self.assertFalse(deliver([('first.service', 'failed')]))
        self.assertFalse(deliver([('first.service', 'failed'), ('second.service', 'failed')]))
        self.assertTrue(deliver([('first.service', 'failed')]))
        self.assertEqual(calls[0], calls[1])
        self.assertNotEqual(calls[0][2], calls[2][2])
        self.assertIn('second.service', calls[2][1])

    def test_successive_watchdog_alerts_arrive_with_smtp_disabled(self):
        path = self.root / 'watchdog.json'
        failures = [('first.service', 'failed'), ('second.service', 'failed')]
        with (patch('src.proj.env.MACHINE.emailable', False),
              patch.object(emailer, '_get_email_setting', side_effect=AssertionError('SMTP settings used'))):
            for units in (failures[:1], failures, failures):
                self.assertTrue(watchdog._deliver_alerts(
                    task_db=Mock(), state=watchdog._load_state(path), unit_failures=units,
                    state_path=path, email_sender=Email.send))
        self.assertEqual(self.run_archive_worker()['published'], 2)
        rows = self.received()
        self.assertEqual(len(rows), 2)
        bodies = [next(path for label, path in row['files'] if label == '正文').read_text() for row in rows]
        for unit, _ in failures:
            self.assertEqual(sum(unit in body for body in bodies), 1)
        self.assertEqual({row['metadata']['smtp_status'] for row in rows}, {'disabled'})
        self.smtp.assert_not_called()

    def test_new_watchdog_alert_is_archived_while_first_smtp_batch_is_pending(self):
        path = self.root / 'watchdog.json'
        failures = [('first.service', 'failed'), ('second.service', 'failed')]
        self.smtp.side_effect = ConnectionError('offline')
        for units in (failures[:1], failures):
            self.assertFalse(watchdog._deliver_alerts(
                task_db=Mock(), state=watchdog._load_state(path), unit_failures=units,
                state_path=path, email_sender=None))
        self.assertEqual(mail_spool.deliver_pending(self.outbox)['published'], 2)
        self.assertEqual(len(self.received()), 2)

        self.smtp.side_effect = None
        with patch('src.proj.util.web.mail_queue.time.time', return_value=4e9):
            for expected in (False, True, True):
                self.assertEqual(watchdog._deliver_alerts(
                    task_db=Mock(), state=watchdog._load_state(path), unit_failures=failures,
                    state_path=path, email_sender=None), expected)
        self.assertEqual(mail_spool.deliver_pending(self.outbox)['published'], 0)
        self.assertEqual(len(self.records()), 2)

    def test_watchdog_retries_archive_without_repeating_accepted_smtp(self):
        path = self.root / 'watchdog.json'
        failures = [('first.service', 'failed')]
        with patch.object(Email, 'retain_notification', return_value=None):
            self.assertFalse(watchdog._deliver_alerts(
                task_db=Mock(), state=watchdog._load_state(path), unit_failures=failures,
                state_path=path, email_sender=None))
        self.assertTrue(watchdog._deliver_alerts(
            task_db=Mock(), state=watchdog._load_state(path), unit_failures=failures,
            state_path=path, email_sender=None))
        self.smtp.assert_called_once()
        self.assertEqual(self.run_archive_worker()['published'], 1)
        row, = self.received()
        self.assertEqual(row['metadata']['smtp_status'], 'sent')

    def test_old_watchdog_batch_reuses_delivery_id_after_restart(self):
        path = self.root / 'watchdog.json'
        state = watchdog._load_state(path)
        key = 'a' * 32
        state['alerts']['delivery_batch'] = {
            'id': key, 'tasks': [], 'units': {'legacy.service': 0}, 'title': 'Original',
            'body': 'Frozen alert body', 'attachments': [],
        }
        watchdog._save_state(path, state)
        with patch('src.proj.env.MACHINE.emailable', False):
            with patch.object(Email, 'retain_notification', return_value=None):
                self.assertFalse(watchdog._deliver_alerts(
                    task_db=Mock(), state=watchdog._load_state(path), unit_failures=[],
                    state_path=path, email_sender=None))
            self.assertTrue(watchdog._deliver_alerts(
                task_db=Mock(), state=watchdog._load_state(path), unit_failures=[],
                state_path=path, email_sender=None))
        self.assertEqual(self.run_archive_worker()['published'], 1)
        row, = self.received()
        self.assertEqual(row['metadata']['notification_id'], 'watchdog-alert:' + key)
        self.smtp.assert_not_called()

    def test_only_archive_runs_without_credentials_and_opt_out_stays_private(self):
        task = AutoRunTask('report', email=False, mail_sync=True)
        task.status = 'Success'
        task.end_time = datetime.now()
        task.task_run_id = 'run-1'
        task.exit_message = 'Done'
        token = CURRENT_TASK.set(task)
        try:
            with patch.object(emailer, '_get_email_setting', side_effect=AssertionError('SMTP settings used')):
                task.send_email()
            task.kwargs['mail_sync'] = None
            task.send_email()
        finally:
            CURRENT_TASK.reset(token)
        self.smtp.assert_not_called()
        self.assertFalse(Email._pending_outbox())
        self.assertTrue(Email.send('Private', 'No sync', mail_sync=False))
        self.assertEqual(len(self.records()), 2)
        mail_spool.deliver_pending(self.outbox)
        item, = self.received()
        self.assertEqual(item['metadata']['smtp_status'], 'disabled')
        self.assertEqual(item['metadata']['task_run_id'], 'run-1')
        self.assertEqual(item['metadata']['notification_id'], 'run-1')

    def test_skipped_results_are_archived_without_smtp_even_when_email_is_enabled(self):
        for name, email, sync in [('daily_update', True, None),
                                  ('production_model_update', True, False),
                                  ('nightly_maintenance', False, None)]:
            task = AutoRunTask(name, email=email, mail_sync=sync)
            task.status = 'Skipped'
            task.end_time = datetime.now()
            task.task_run_id = name
            task.exit_message = 'No work needed'
            task.email_sender = Mock()
            token = CURRENT_TASK.set(task)
            try:
                with patch.object(emailer, '_get_email_setting', side_effect=AssertionError('SMTP settings used')):
                    task.send_email()
            finally:
                CURRENT_TASK.reset(token)
            task.email_sender.assert_not_called()

        records = [json.loads(path.read_text()) for path in self.records()]
        metadata = {row['task']: row for row in records}
        self.assertEqual(set(metadata), {'daily_update', 'production_model_update', 'nightly_maintenance'})
        for record in metadata.values():
            self.assertEqual((record['status'], record['smtp_status']), ('Skipped', 'disabled'))
        self.assertFalse(metadata['production_model_update']['sync'])
        self.assertEqual(self.run_archive_worker()['published'], 2)
        self.assertEqual({row['metadata']['task'] for row in self.received()}, {'daily_update', 'nightly_maintenance'})
        self.assertFalse(Email._pending_outbox())
        self.smtp.assert_not_called()

    def test_server_can_archive_project_mail_while_smtp_is_disabled(self):
        with patch('src.proj.env.MACHINE.emailable', False), \
                patch.object(emailer, '_get_email_setting', side_effect=AssertionError('SMTP settings used')):
            self.assertFalse(Email.send('Summary', 'Done'))
            self.assertTrue(TaskResultMail(self.root / 'task-mail')('Task report', 'Done'))
            self.assertFalse(Email.enqueue_once('Nightly checkpoint', 'Done', delivery_id='checkpoint'))
            self.assertEqual(self.run_archive_worker()['published'], 3)
        self.smtp.assert_not_called()
        self.assertEqual({row['metadata']['smtp_status'] for row in self.received()}, {'disabled'})

    def test_script_tool_settings_and_reuse(self):
        class Recorder:
            kwargs = {}

            def __call__(self, func):
                return lambda *args, **kwargs: (self.kwargs.copy(), func(*args, **kwargs))

        def settings(tool, **runtime):
            receiver = Recorder()
            backend = MagicMock(side_effect=lambda func: func, **{
                'task_id': 'fixture.py@123',
                'effective_kwargs.side_effect': lambda kwargs: kwargs,
            })
            with patch.object(tool, '_new_autorun_task', return_value=receiver),                     patch.object(tool, '_new_backend_recorder', return_value=backend),                     patch('src.ops.scheduling.maintenance_gate.script_permit', side_effect=nullcontext), \
                    patch('src.ops.scheduling.runner.inherited_lock', return_value=True), \
                    patch('src.ops.tasks.script_tool._resolve_script_header_path', return_value=Path('script.py')), \
                    patch('src.ops.tasks.ScriptHeader.read_from_file',
                          return_value=SimpleNamespace(mail_sync=True, email=False)):
                wrapped = tool(lambda: 'done')
                first, _ = wrapped(**runtime)
                second, _ = wrapped()
            return first, second

        script, _ = settings(ScriptTool('report'), email=True, mail_sync=False)
        self.assertEqual(script, {'email': True, 'mail_sync': False})
        _, api = settings(ScriptTool('report', source_mode='api', interaction={'email': False, 'mail_sync': True}),
                          email=True, mail_sync=False)
        self.assertEqual(api, {'email': False, 'mail_sync': True})
        _, decorator = settings(ScriptTool('report', source_mode='api', mail_sync=True, interaction={'email': False}),
                                mail_sync=False)
        self.assertTrue(decorator['mail_sync'])

    def test_cli_and_programmatic_notification_settings_share_the_real_recorder(self):
        from src.ops.tasks.recorder import BackendTaskRecorder

        tool = ScriptTool('training', email=True)
        with patch('sys.argv', ['train.py', '--email=0', '--mail_sync=true']):
            recorder = BackendTaskRecorder(**tool._recorder_kwargs)
        with patch.object(recorder, '_func_return'):
            @recorder
            def notification_settings(email, mail_sync, **kwargs):
                return email, mail_sync

            self.assertEqual(notification_settings(), (False, True))
            self.assertEqual(notification_settings(email=True, mail_sync=False), (True, False))

        db = TaskDatabase()
        self.assertEqual(db.db_path, self.root / 'tasks.db')
        self.assertEqual(db.task_count(), 1)
        task = db.get_task(recorder.task_id)
        self.assertIsNotNone(task)
        assert task is not None
        self.assertEqual((task.status, task.pid), ('complete', os.getpid()))
        self.assertIsNotNone(task.end_time)

    def test_split_mail_keeps_one_complete_message_and_retries_only_missing_parts(self):
        attachments = [self.root / f'report-{index}.bin' for index in range(4)]
        for attachment in attachments:
            attachment.write_bytes(os.urandom(8_000))
        transport = Mock(side_effect=[False] + [True] * 8)
        directory = self.root / 'task-delivery'
        self.assertFalse(TaskResultMail(directory, max_bytes=20_000, transport=transport)(
            'Training report', 'Done', attachments=attachments))
        ledger = json.loads((directory / 'delivery.json').read_text())
        self.assertGreater(len(ledger['messages']), 1)
        self.assertTrue(retry_delivery(directory, transport=transport))
        self.assertEqual(transport.call_count, len(ledger['messages']) + 1)
        mail_spool.deliver_pending(self.outbox)
        row, = self.received()
        self.assertEqual(row['metadata']['notification_id'], ledger['notification_id'])
        self.assertEqual([path.read_bytes() for _, path in row['files'][2:]],
                         [attachment.read_bytes() for attachment in attachments])

    def test_rl_volumes_share_an_archive_when_retry_sends_only_failed_volume(self):
        from src.res.experimental.rl.bundle import send_bundle

        metadata = self.root / 'run.json'
        metadata.write_text('{}')
        parts = [self.root / 'report.zip.001', self.root / 'report.zip.002']
        for index, part in enumerate(parts):
            part.write_bytes(bytes([index]))
        # A submission error for the first volume permits the second to proceed.
        error = OSError('SMTP submission failed')
        setattr(error, 'mail_stage', 'submit')
        self.smtp.side_effect = [error, None, None]
        with patch('src.res.experimental.rl.bundle._parts', return_value=({'run_id': 'run'}, parts)), \
                patch('src.ops.artifact_exchange.research.bundle_delivery', return_value=None):
            send_bundle(metadata)
            for ledger in self.outbox.glob('.external/*/payload/manifest.json'):
                state = json.loads(ledger.read_text())
                for payload in state['messages']:
                    payload['next_retry_at'] = 0
                ledger.write_text(json.dumps(state))
            result = send_bundle(metadata, only_failed=True)
        self.assertTrue(all(item['sent'] for item in result['parts'].values()))
        self.assertEqual(self.smtp.call_count, 3)
        self.assertEqual(len(self.records()), 1)
        mail_spool.deliver_pending(self.outbox)
        row, = self.received()
        self.assertEqual(row['metadata']['volumes'], [part.name for part in parts])
        self.assertEqual([path.read_bytes() for _, path in row['files'][3:]], [b'\x00', b'\x01'])

    def test_startup_mail_is_excluded(self):
        with patch('logging.FileHandler'), patch('logging.basicConfig'):
            module = runpy.run_path(str(Path(__file__).resolve().parents[2] / 'scripts/_miscellaneous/startup_notifier.py'))
        with patch('smtplib.SMTP') as smtp:
            self.assertTrue(module['send_email']('Startup', 'Booted', dict(
                sender_email='server@example.test', receiver_email='ops@example.test',
                server='smtp.example.test', port=25, password='mock')))
        smtp.return_value.sendmail.assert_called_once()
        self.assertEqual(self.records(), [])

    def test_same_id_preserves_first_content_and_distinct_calls_stay_distinct(self):
        message = Email.message('First', 'original')
        self.assertEqual(Email.retain_notification(message, notification_id='same'), 'same')
        self.assertIsNone(Email.retain_notification(Email.message('Changed'), notification_id='same'))
        self.assertTrue(Email.send('First', 'original'))
        self.assertTrue(Email.send('First', 'original'))
        self.assertEqual(mail_spool.deliver_pending(self.outbox)['published'], 3)
        self.assertEqual([row['label'].split(': ')[-1] for row in self.received()], ['First'] * 3)
