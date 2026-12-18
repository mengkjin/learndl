"""Offline checks for the explicit drained v2 to v3 checkout transition."""
from __future__ import annotations

from contextlib import closing, nullcontext
from time import time
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from runs import migrate_training_queue_v3 as migration
from src.ops import version_patch
from src.ops.scheduling import autofix, config

__all__ = []


class UpgradeTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.directory = self.root / 'scheduling'
        self.directory.mkdir()
        (self.root / 'control').mkdir()
        (self.root / 'control/admission.lock').touch()
        self.enterContext(patch.object(migration.os, 'getuid', return_value=1000))
        triggers = migration._trigger_receipt(self.directory, 'b' * 40)
        triggers.parent.mkdir()
        triggers.write_text('{"maintenance": []}')
        self.enterContext(patch.object(migration, 'state_dir', return_value=self.root / 'control'))
        self.enterContext(patch.object(migration, 'runtime_dir', return_value=self.directory))
        self.enterContext(patch.object(migration, 'permit', return_value=nullcontext()))
        self.enterContext(patch.object(migration, 'code_lease', return_value=nullcontext()))
        self.enterContext(patch.object(migration, 'queue_lock', return_value=nullcontext()))
        self.enterContext(patch.object(migration.install_request, 'reconcile', return_value={}))
        self.enterContext(patch.object(migration.priority, 'enabled', return_value=False))
        self.enterContext(patch.object(migration, 'training_blocker', return_value=None))
        controls = Mock()
        controls.rows.return_value = []
        controls.scheduled.return_value = []
        self.enterContext(patch.object(migration, 'Store', return_value=controls))
        self.enterContext(patch.object(autofix, 'recorded_task_blocker', return_value=None))
        self.store = Mock()
        self.store.owned.return_value = []
        self.enterContext(patch.object(migration, 'RunStore', return_value=self.store))
        self.state = dict(mode='legacy', target='legacy', requests={})
        self.enterContext(patch.object(migration.training_scheduler, 'status', return_value=self.state))

    def test_busy_and_outstanding_ticket_block_even_with_no_candidates(self):
        self.state['requests'] = {'live': {}}
        self.assertIn('live', ' '.join(migration._drain_blockers(self.directory)))
        self.state['requests'] = {}
        folder = self.directory / 'maintenance-resumes'
        folder.mkdir()
        (folder / 'old.json').write_text('{"id": "old"}')
        self.store.get.return_value = {}
        self.assertIn('ticket old', ' '.join(migration._drain_blockers(self.directory)))
        self.store.get.return_value = {'phase': 'complete'}
        self.assertEqual(migration._drain_blockers(self.directory), [])

    def test_retry_uses_the_latest_attempt_for_the_same_ticket(self):
        folder = self.directory / 'maintenance-resumes'
        folder.mkdir()
        (folder / 'old.json').write_text('{"id":"old","training_priority":"idle"}')
        self.store.get.return_value = {'phase': 'error'}
        attempts = [{'resume_ticket_id': 'old', 'phase': 'complete'}]
        self.store.owned.return_value = attempts
        self.assertEqual(migration._drain_blockers(self.directory), [])
        attempts.append({'resume_ticket_id': 'old', 'phase': 'deferred'})
        self.assertIn('ticket old', ' '.join(migration._drain_blockers(self.directory)))

    def test_prepare_reports_independent_blockers_before_recording_timers(self):
        target = 'c' * 40
        self.state['requests'] = {'running-fit': {}}
        with (patch.object(migration.sys, 'platform', 'linux'),
              patch.object(migration, '_pin', return_value='a' * 40),
              patch.object(migration, '_pause_deadline', return_value=0),
              patch.object(version_patch, 'status',
                           return_value=dict(ready=False, applied='0.7.33', target='0.7.34', pending=[])),
              patch.object(migration, '_backup_sources', return_value={}),
              patch.object(migration.shutil, 'disk_usage', return_value=Mock(free=0)),
              patch.object(migration, '_unit_files') as read_units):
            with self.assertRaises(RuntimeError) as raised:
                migration.main(target, prepare=True)
            read_units.assert_not_called()
        for blocker in ('running-fit', 'Pause business', 'Old version patches', 'Insufficient free space'):
            self.assertIn(blocker, str(raised.exception))
        self.assertFalse(migration._trigger_receipt(self.directory, target).exists())

    def test_repeated_pause_chain_and_unpublished_ticket_drain(self):
        folder = self.directory / 'maintenance-resumes'
        folder.mkdir()
        rows = {
            'original': {'id': 'original', 'phase': 'deferred', 'returncode': 75},
            'successor': {'id': 'successor', 'phase': 'complete'},
        }
        for name, parent, ready in (('original', None, True), ('successor', 'original', True),
                                    ('unpublished', None, False)):
            (folder / f'{name}.json').write_text(json.dumps(dict(id=name, managed_parent=parent, ready=ready)))
        self.store.get.side_effect = lambda name: rows.get(name, {})
        with patch.object(migration, 'evidence', return_value={'script_outcome': 'maintenance_paused'}):
            self.assertEqual(migration._drain_blockers(self.directory), [])
            rows['successor']['phase'] = 'error'
            self.assertIn('no verified terminal outcome', ' '.join(migration._drain_blockers(self.directory)))
        self.assertTrue((folder / 'unpublished.json').is_file())

    def test_legacy_schedule_failure_requires_terminal_evidence_and_a_bound_pause(self):
        folder = self.directory / 'maintenance-resumes'
        folder.mkdir()
        ticket = dict(id='resume', entry='schedule', ready=True, managed_parent='pause')
        path = folder / 'resume.json'
        path.write_text(json.dumps(ticket))
        rows = {
            'pause': dict(id='pause', phase='deferred', returncode=75),
            'resume': dict(id='resume', owner='idle_worklist', task_kind='maintenance_resume',
                           phase='error', started_at=10, finished_at=20, returncode=1),
        }
        self.store.get.side_effect = lambda key: rows.get(key, {})
        proof: dict[str, dict[str, object]] = {
            'pause': dict(script_outcome='maintenance_paused', training_run_id='resume'),
            'resume': dict(script_outcome='error', training_status='failed'),
        }
        with patch.object(migration, 'evidence', side_effect=lambda _, key: proof.get(key, {})):
            self.assertEqual(migration._drain_blockers(self.directory), [])
            self.assertEqual(json.loads(path.read_text()), ticket)
            self.store.put.assert_not_called()
            for change in (dict(training_priority='idle'), dict(ready=False), dict(entry='model_update')):
                path.write_text(json.dumps(ticket | change))
                self.assertTrue(migration._drain_blockers(self.directory))
            path.write_text(json.dumps(ticket))
            for change in (dict(phase='running'), dict(returncode=-9), dict(finished_at=None),
                           dict(task_kind='other'), dict(suppress_auto_recovery=True)):
                with patch.dict(rows['resume'], change):
                    self.assertTrue(migration._drain_blockers(self.directory))
            with patch.dict(proof['pause'], training_run_id='other'):
                self.assertTrue(migration._drain_blockers(self.directory))
            rows['resume']['returncode'] = -15
            proof['resume'] = dict(training_status='running')
            self.assertTrue(migration._drain_blockers(self.directory))
            for reason, retry in (('interrupted', True), ('oom', False), ('interrupted', False)):
                proof['resume']['recovery'] = dict(exit_reason=reason, retry=retry)
                self.assertEqual(bool(migration._drain_blockers(self.directory)), retry or reason != 'interrupted')
            self.store.owned.return_value = [dict(id='another', resume_ticket_id='resume', phase='error')]
            self.assertTrue(migration._drain_blockers(self.directory))

    def test_retry_before_checkout_refreshes_snapshot(self):
        with patch.object(migration, 'git', return_value=json.dumps(migration._BEFORE)):
            original = migration._snapshot(self.directory, 'a'*40, 'b'*40, {})
            with closing(sqlite3.connect(self.directory / 'runs.sqlite')) as db, db:
                db.execute('CREATE TABLE receipts(id TEXT)')
                db.execute("INSERT INTO receipts VALUES ('after-interruption')")
            refreshed = migration._snapshot(self.directory, 'a'*40, 'b'*40,
                                            {'scheduling-runs.sqlite': self.directory / 'runs.sqlite'})
        self.assertEqual(original, refreshed)
        with closing(sqlite3.connect(refreshed / 'scheduling-runs.sqlite')) as db:
            self.assertEqual(db.execute('SELECT * FROM receipts').fetchall(), [('after-interruption',)])
        self.assertEqual(len(list(refreshed.parent.glob('*.previous-*'))), 1)

    def test_capture_requires_stopped_timers_and_drained_services(self):
        old, new = 'a' * 40, 'c' * 40
        units = {'learndl-watchdog.timer': 'timer', 'learndl-watchdog.service': 'service'}
        timer = {'UnitFileState': 'enabled', 'ActiveState': 'active'}
        service = {'ActiveState': 'active'}
        with (patch.object(migration, '_unit_files', return_value=units),
              patch.object(migration, '_unit_state', side_effect=lambda name: timer if name.endswith('.timer') else service),
              patch.object(config, 'require_installed_config', return_value={'scheduler_version': 3})):
            migration._prepare(self.directory, old, new, {})
            with self.assertRaisesRegex(RuntimeError, 'timer still enabled or active'):
                migration._check_stopped(self.directory, old, new)
            receipt = migration._trigger_receipt(self.directory, new)
            initial = receipt.read_bytes()
            timer.update(UnitFileState='disabled', ActiveState='inactive')
            with self.assertRaisesRegex(RuntimeError, 'service to finish'):
                migration._check_stopped(self.directory, old, new)
            service['ActiveState'] = 'inactive'
            migration._check_stopped(self.directory, old, new)
            migration._prepare(self.directory, old, new, {})
            self.assertEqual(receipt.read_bytes(), initial)
            self.assertEqual(json.loads(initial)['states']['learndl-watchdog.timer']['ActiveState'], 'active')

    def test_root_is_rejected_before_accessing_upgrade_state(self):
        with (patch.object(migration.sys, 'platform', 'linux'),
              patch.object(migration.os, 'getuid', return_value=0),
              patch.object(migration, '_pin') as pin):
            with self.assertRaisesRegex(ValueError, 'service user'):
                migration.main('b' * 40)
            pin.assert_not_called()

    def test_verified_target_does_not_register_installation_again(self):
        target = 'b' * 40
        from src.ops.scheduling.install_impact import generation

        installed = dict(scheduler_version=3)
        (self.directory / 'installed.json').write_text(json.dumps(installed))
        receipt = {'id': 'original', 'phase': 'success',
                   'verification': {'approved_head': target, 'result': 'verified', 'calendar_verified_at': 100.0,
                                    'generation': generation(installed)}}
        with (patch.object(migration.sys, 'platform', 'linux'),
              patch.object(migration, '_pin', return_value=target),
              patch.object(migration.install_request, 'reconcile', return_value=receipt),
              patch.object(migration.subprocess, 'run') as run):
            self.assertEqual(migration.main(target), 0)
            run.assert_not_called()

    def test_pinned_transition_and_retry_after_install_failure(self):
        old, new = 'a'*40, 'b'*40
        head = [old]
        commands = []
        def git(*args):
            if args[0] == 'rev-parse':
                return new if args[1] == '@{u}' else head[0]
            if args[0] == 'show':
                return json.dumps(migration._AFTER if args[1].startswith(new) else migration._BEFORE)
            return head[0] if args[0] == 'merge-base' else ''

        def run(args, **kwargs):
            commands.append(args)
            if args[0] == 'git':
                self.assertEqual(args[-5:], ['merge', '--ff-only', '--no-edit', '--no-overwrite-ignore', new])
                head[0] = new
            else:
                self.assertEqual(args[1:4], ['-m', 'src.ops.scheduling.installer', 'defer'])
            return Mock(returncode=1 if len(commands) == 2 else 0)

        with closing(sqlite3.connect(self.directory / 'runs.sqlite')) as db:
            db.execute('CREATE TABLE receipts(id TEXT)')
            db.execute("INSERT INTO receipts VALUES ('prior')")
            db.commit()
        with (patch.object(migration.sys, 'platform', 'linux'), patch.object(migration, 'git', side_effect=git),
              patch.object(migration, '_check_stopped'),
              patch.object(migration, '_pause_deadline', return_value=time() + 600),
              patch.object(migration, '_preflight', return_value={'scheduling-runs.sqlite': self.directory / 'runs.sqlite'}),
              patch.object(migration.subprocess, 'run', side_effect=run)):
            with self.assertRaisesRegex(ValueError, 'upstream'):
                migration.main('c'*40)
            self.assertEqual(migration.main(new), 1)
            self.assertEqual(migration.main(new), 0)
            self.assertEqual(len(commands), 3)
            saved = self.directory / 'contract-migrations' / new / 'scheduling-runs.sqlite'
            with closing(sqlite3.connect(saved)) as db:
                self.assertEqual(db.execute('SELECT * FROM receipts').fetchall(), [('prior',)])
            saved.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'snapshot'):
                migration.main(new)
