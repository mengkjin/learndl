"""Real local Git repositories; no remote service, training or email required."""
from __future__ import annotations

__all__ = [
    'GitUpdateTest',
    'TrainingActivityTest',
    'WatchdogUpdateOrderTest',
]

import json
import os
import subprocess
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, chdir, nullcontext
from pathlib import Path
from types import SimpleNamespace
from threading import Event
from typing import Any, cast
from unittest.mock import Mock, patch

import portalocker
import psutil

from src.ops.scheduling import checkout, maintenance_activity, upgrade_mail_store, upgrade_notifications, git_block_notice

from src.ops.scheduling import git_update as updater
from src.ops.watchdog import JobResult, WatchdogJob, run_watchdog
from src.proj import PATH
from src.proj.util.script import FitLock


class GitUpdateTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / 'source'
        self.checkout = self.root / 'server'
        self.source.mkdir()
        self.git(self.source, 'init', '-b', 'master')
        self.git(self.source, 'config', 'user.email', 'test@example.invalid')
        self.git(self.source, 'config', 'user.name', 'Test')
        self.commit('code.py', 'VALUE = 1\n')
        self.git(self.root, 'clone', str(self.source), str(self.checkout))
        self.git(self.checkout, 'config', 'user.email', 'test@example.invalid')
        self.git(self.checkout, 'config', 'user.name', 'Test')
        self.before = self.git(self.checkout, 'rev-parse', 'HEAD')
        self.commit('code.py', 'VALUE = 2\n')
        self.after = self.git(self.source, 'rev-parse', 'HEAD')
        self.enterContext(patch.object(checkout, 'runtime_dir', return_value=self.root / 'runtime'))
        self.training_blocker = maintenance_activity.training_blocker
        self.busy = self.enterContext(patch.object(maintenance_activity, 'training_blocker', return_value=None))
        self.enterContext(patch.object(updater, 'runtime_dir', return_value=self.root / 'runtime'))
        self.enterContext(patch.object(upgrade_mail_store, 'runtime_dir', return_value=self.root / 'runtime'))
        self.enterContext(patch('src.proj.MACHINE', SimpleNamespace(platform_server=True, name='test-server')))

    def git(self, directory, *args):
        return subprocess.check_output(['git', '-c', 'core.hooksPath=/dev/null', '-C', str(directory), *args],
                                       stderr=subprocess.DEVNULL, text=True).strip()

    def commit(self, filename, content):
        path = self.source / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        self.git(self.source, 'add', filename)
        self.git(self.source, 'commit', '-m', 'test update')

    def update(self):
        return updater.check_and_update({'max_seconds': 45}, root=self.checkout)

    def test_autofix_update_mail_does_not_claim_execution_status(self):
        self.commit('configs/automation/autofix.yaml', 'schema_version: 1\nfixes: []\n')
        result = self.update()
        self.assertEqual(result['status'], 'updated')
        self.assertTrue(any('autofix definitions changed' in item for item in result['follow_up']))
        self.assertTrue(any('does not confirm Autofix startup' in item for item in result['follow_up']))

    def test_clean_master_fast_forwards_then_is_up_to_date(self):
        result = self.update()
        self.assertEqual(result['status'], 'updated')
        self.assertEqual((result['before'], result['after']), (self.before, self.after))
        self.assertEqual((self.checkout / 'code.py').read_text(), 'VALUE = 2\n')
        self.assertEqual(self.update()['status'], 'up_to_date')

    def test_git_notice_reads_installation_decision_from_new_checkout(self):
        self.commit('configs/automation/README.md', 'Updated documentation')
        self.commit('src/ops/maintenance_logs.py', '# New HTML attachment renderer')
        for part in ('src', 'src/ops/scheduling'):
            self.commit(part + '/__init__.py', '')
        self.commit('src/ops/scheduling/install_check.py',
                    'import sys\nassert sys.argv[1:] == ["--summary"]\nsys.stdout.write("Watchdog installation: current")')
        updated = self.update()
        self.assertEqual(updated['follow_up'], ['Watchdog installation: current'])
        self.assertEqual(self.git(self.checkout, 'status', '--porcelain'), '')
        sender = Mock(return_value=True)
        self.assertTrue(upgrade_notifications.deliver_update_emails(sender, notice_id=updated['notification_id']))
        self.assertIn('Follow-up: Watchdog installation: current', sender.call_args.args[1])

    def test_incompatible_process_contract_blocks_checkout_before_switching_files(self):
        path = 'configs/automation/process_contracts.json'
        versions = dict(leases=1, queue=1, ledger=1, resume_ticket=1)
        self.commit(path, json.dumps(versions))
        self.assertEqual(self.update()['status'], 'updated')
        before = self.git(self.checkout, 'rev-parse', 'HEAD')
        for contents, reason in ((json.dumps(dict(versions, queue=2)), 'queue (1 -> 2)'),
                                 ('{}', 'Invalid worker contract')):
            self.commit(path, contents)
            result = self.update()
            self.assertEqual(result['status'], 'blocked')
            self.assertIn(reason, result['reason'])
            self.assertEqual(self.git(self.checkout, 'rev-parse', 'HEAD'), before)
        self.git(self.source, 'rm', path)
        self.git(self.source, 'commit', '-m', 'remove declaration')
        self.assertIn('declaration removed', self.update()['reason'])
        self.assertEqual(self.git(self.checkout, 'rev-parse', 'HEAD'), before)

    def test_manual_upgrade_checks_advertisement_then_cleans_only_for_pinned_head(self):
        from src.ops.scheduling import manual_pull

        paths = SimpleNamespace(**{name: self.checkout / name for name in ('srcs', 'scpt', 'conf', 'resource')})
        with chdir(self.checkout), patch.object(manual_pull, 'PATH', paths), \
                patch.object(manual_pull, 'MACHINE', SimpleNamespace(platform_coding=False)):
            pull = manual_pull.ManualPull(verbose_level=0)
            self.assertEqual(pull.incoming_head(), self.after)
            self.assertEqual(self.git(self.checkout, 'rev-parse', '@{u}'), self.before)
            (self.checkout / 'code.py').write_text('local edits')
            scratch = self.checkout / 'scratch'
            scratch.touch()
            self.commit('more.py', 'more code')
            with self.assertRaisesRegex(ValueError, 'Upstream changed'):
                pull.run(target=self.after)
            self.assertTrue(scratch.exists())
            self.assertEqual((self.checkout / 'code.py').read_text(), 'local edits')
            target = pull.incoming_head()
            self.assertIsNotNone(target)
            pull.run(target=target)
            self.assertFalse(scratch.exists())
            self.assertIsNone(pull.incoming_head())
            self.commit('configs/automation/process_contracts.json',
                        json.dumps(dict(leases=2, queue=1, ledger=1, resume_ticket=1)))
            scratch.touch()
            with self.assertRaisesRegex(ValueError, 'leases'):
                pull.run(target=pull.incoming_head())
            self.assertTrue(scratch.exists())
            self.assertEqual(self.git(self.checkout, 'rev-parse', 'HEAD'), target)
            self.git(self.checkout, 'merge', '--ff-only', '@{u}')
            self.git(self.checkout, 'commit', '--allow-empty', '-m', 'local commit')
            self.assertIsNone(pull.incoming_head())

    def test_post_install_fast_forward_is_verified_before_training_admission(self):
        from src.ops.scheduling import channels, maintenance_gate, priority
        from src.ops.scheduling.autofix_store import initialize, Store

        control = (self.root / 'control').resolve()
        initialize(control, self.checkout.resolve())
        store = Store(control)
        priority.initialize(store)
        channels.initialize(store)
        for module in (channels, priority):
            self.enterContext(patch.object(module, 'installed_config', return_value={'scheduler_version': 3}))
        self.enterContext(patch('src.ops.scheduling.autofix_store.state_dir', return_value=control))
        self.enterContext(patch.object(maintenance_gate, 'state_dir', return_value=control))
        channels.set_install_git_check(store, 'install-1')

        def research():
            return maintenance_gate.permit(directory=control, task_class='research', blocking=False)

        with self.assertRaisesRegex(maintenance_gate.MaintenanceBusy, 'post-install Git'), research():
            self.fail('training started before post-install Git check')
        options = {'enabled': True}
        updated = updater.check_and_update(options, root=self.checkout)
        self.assertEqual((updated['after'], updated['post_install_request_id']), (self.after, 'install-1'))
        self.assertIsNone(channels.pending_install_git_check(control))
        with self.assertRaisesRegex(maintenance_gate.MaintenanceBusy, 'checkout requires verification'), research():
            self.fail('training started in an unverified checkout')
        self.assertEqual(updater.check_and_update(options, root=self.checkout)['status'], 'verified')
        with research():
            self.assertEqual(self.git(self.checkout, 'rev-parse', 'HEAD'), self.after)

    def test_ordinary_git_only_drains_continuous_maintenance_after_other_leases_end(self):
        from src.ops import maintenance_work, patch_admission, version_patch
        from src.ops.scheduling import channels, data_maintenance, git_handoff, maintenance_gate, priority, runner
        from src.ops.scheduling import config as schedule_config, run_store as runtime_state
        from src.ops.scheduling.autofix_store import Store, initialize
        from src.ops.scheduling.run_store import RunStore

        control = self.root.resolve() / 'control'
        runtime = self.root.resolve() / 'runtime'
        initialize(control, self.checkout.resolve())
        store = Store(control)
        priority.initialize(store)
        channels.initialize(store)
        task = data_maintenance.TASK
        config = {'scheduler_version': 3, 'version_patch': True, 'watchdog': {'jobs': {task: {'enabled': True}}}}
        for module in (channels, priority, data_maintenance, schedule_config):
            self.enterContext(patch.object(module, 'installed_config', return_value=config))
        for module in (updater, upgrade_mail_store, schedule_config, data_maintenance, runtime_state):
            self.enterContext(patch.object(module, 'runtime_dir', return_value=runtime))
        self.enterContext(patch('src.ops.scheduling.autofix_store.state_dir', return_value=control))
        self.enterContext(patch.object(maintenance_gate, 'state_dir', return_value=control))
        self.enterContext(patch('src.ops.scheduling.install_request.current', return_value={}))
        self.enterContext(patch('src.ops.scheduling.install_request.reconcile', return_value={}))
        self.enterContext(patch.object(patch_admission, 'admission_reason', return_value=None))
        self.enterContext(patch.object(patch_admission, 'needs_migration', return_value=False))
        self.enterContext(patch('src.ops.patch_services.PatchServices.reconcile_needed', return_value=False))
        apply_patches = self.enterContext(patch.object(version_patch, 'apply_pending', return_value={'status': 'ready'}))
        self.enterContext(patch.object(data_maintenance, '_yield_reason', return_value=None))
        self.enterContext(patch.object(git_handoff, '_HANDOFF_SECONDS', 5.))
        self.enterContext(patch.dict(os.environ, LEARNDL_MANAGED_RUN='repair'))
        runtime.mkdir()
        folder = runtime / 'data-maintenance'
        folder.mkdir()
        supervisor_pid, worker_pid = os.getppid(), os.getpid()
        runs = RunStore(runtime / 'runs.sqlite')
        run = dict(id='repair', phase='running', task=task, owner=task, runner_pid=supervisor_pid, pid=worker_pid,
                   runner_created=psutil.Process(supervisor_pid).create_time(),
                   process_created=psutil.Process(worker_pid).create_time())
        runs.put(run)
        self.enterContext(patch.object(maintenance_activity, 'active_runs', side_effect=runs.active))
        self.busy.side_effect = self.training_blocker
        self.enterContext(patch.object(FitLock, 'is_held', return_value=False))
        self.enterContext(patch.object(PATH, 'lc_machine', self.root))

        # Exercise real exclusion on macOS too. Only the Linux kernel's owner
        # snapshot is supplied by the fixture, including ScriptTool's extra reader.
        supervisor, gate, code = folder / 'supervisor.lock', control / 'gate.lock', runtime / 'git_update.lock'
        git_worker = runtime / 'git-worker.lock'
        owners = {supervisor: {('WRITE', supervisor_pid)}, gate: {('READ', supervisor_pid)},
                  code: {('READ', supervisor_pid), ('READ', worker_pid)}, git_worker: {('WRITE', worker_pid)}}
        self.enterContext(patch.object(git_handoff, 'flock_holders', side_effect=lambda *paths: {
            path: owners[path].copy() for path in paths}))

        published = Event()
        atomic_json = git_handoff.atomic_json

        def publish(path, row):
            atomic_json(path, row)
            published.set()

        options = {'enabled': True}
        guard = data_maintenance.checkpoint()
        self.addCleanup(guard.close)
        with (patch.object(git_handoff, 'atomic_json', side_effect=publish),
              ThreadPoolExecutor(1) as pool, ExitStack() as continuous):
            continuous.enter_context(portalocker.Lock(supervisor, timeout=0))
            continuous.enter_context(portalocker.Lock(gate, timeout=0, flags=portalocker.LOCK_SH | portalocker.LOCK_NB))
            continuous.enter_context(version_patch.code_lease(runtime, shared=True))
            for index, channel in enumerate(('research', 'data'), 1):
                other_pid = max(supervisor_pid, worker_pid) + index
                with self.subTest(channel=channel), version_patch.code_lease(runtime, shared=True):
                    owners[code].add(('READ', other_pid))
                    if channel == 'research':
                        owners[gate].add(('READ', other_pid))
                    self.assertEqual(pool.submit(updater.check_and_update, options, root=self.checkout).result(10)['status'],
                                     'deferred')
                    self.assertFalse(git_handoff.pending(store))
                    self.assertIsNone(data_maintenance._system_request())
                    guard.last_probe = 0.
                    guard(task='formulas', stage='values', item=str(index))
                    data_maintenance.show_progress(guard, 'factor_values', index, 3, 'factor_dates')
                    owners[gate].discard(('READ', other_pid))
                    owners[code].remove(('READ', other_pid))
            self.assertFalse(published.is_set())
            self.assertFalse((runtime / 'training-git-request.json').exists())
            # A still-running process from before a manual rollout cannot
            # acknowledge the new handoff. It keeps its existing compute lease.
            self.assertEqual(pool.submit(updater.check_and_update, options, root=self.checkout).result(10)['status'],
                             'deferred')
            self.assertFalse(published.is_set())
            self.assertFalse(git_handoff.pending(store))
            run['git_handoff'] = True
            runs.put(run)
            with patch.object(git_handoff, '_HANDOFF_SECONDS', .02):
                timed_out = pool.submit(updater.check_and_update, options, root=self.checkout).result(10)
                self.assertEqual(timed_out['status'], 'deferred')
                self.assertTrue(published.is_set())
                self.assertFalse(git_handoff.pending(store))
                self.assertIsNone(data_maintenance._system_request())
                published.clear()

            update = pool.submit(updater.check_and_update, options, root=self.checkout)
            self.assertTrue(published.wait(3))
            with portalocker.Lock(control / 'admission.lock', mode='r+', timeout=2):
                self.assertEqual(channels.preferred_maintenance(store, 'research'), git_handoff.REQUEST)
                owners[git_worker].clear()
                self.assertIsNone(channels.preferred_maintenance(store, 'research'))
                self.assertIsNone(data_maintenance._system_request())
                owners[git_worker].add(('WRITE', worker_pid))
            with version_patch.code_lease(runtime, shared=True):
                owners[code].add(('READ', other_pid))
                self.assertIsNone(data_maintenance._system_request())
                owners[code].remove(('READ', other_pid))
            guard.last_probe = 0.
            with self.assertRaisesRegex(data_maintenance.MaintenanceYield, 'Git update ready'):
                guard(item='3')
            self.assertEqual(guard.position['work_progress']['done'], 2)
            data_maintenance.report(task, status='waiting', reason=git_handoff.REQUEST, **guard.position)
            guard.close()
            runs.put(dict(run, returncode=75, exited_at=time.time()))
            continuous.close()
            outcome = update.result(10)
            self.assertEqual(outcome['status'], 'updated', outcome)
            self.assertTrue(priority.read(store)['ordinary_git'])
            self.assertEqual(runs.get('repair')['phase'], 'running')  # Watchdog finalizes separately.

        with (patch.object(maintenance_work, 'reconcile_continuous') as reconcile,
              patch.object(maintenance_work, 'ready', return_value={'formulas': 0}),
              patch.object(data_maintenance, 'head', side_effect=lambda: self.git(self.checkout, 'rev-parse', 'HEAD')),
              patch.object(runner, '_run', return_value=runner.CalendarExit(0)) as resume):
            data_maintenance.tick()
            resume.assert_not_called()
            self.assertEqual(data_maintenance.read(task)['work_progress']['done'], 2)
            self.assertEqual(updater._channel_update(self.checkout, options, verify_only=True)['status'], 'verified')
            apply_patches.assert_called_once()
            runs.put(dict(runs.get('repair'), phase='paused'))
            data_maintenance.tick()
            reconcile.assert_called_once_with(self.after)
            resume.assert_called_once()
            self.assertEqual(resume.call_args.kwargs['maintenance_head'], self.after)

    def test_success_mail_is_durable_retried_and_not_repeated(self):
        result = self.update()
        self.assertIn('notification_id', result)
        sender = Mock(side_effect=[False, OSError('SMTP unavailable'), True])
        self.assertFalse(upgrade_notifications.deliver_update_emails(sender))
        self.assertFalse(upgrade_notifications.deliver_update_emails(sender))
        self.assertTrue(upgrade_notifications.deliver_update_emails(sender))
        self.assertIn(self.before, sender.call_args.args[1])
        self.assertIn(self.after, sender.call_args.args[1])
        self.assertIn('code.py', sender.call_args.args[1])
        self.assertIn('test-server', sender.call_args.args[0])
        self.assertEqual(self.update()['status'], 'up_to_date')
        upgrade_notifications.queue_update_email(result, self.checkout)
        self.assertTrue(upgrade_notifications.deliver_update_emails(sender))
        self.assertEqual(sender.call_count, 3)

    def test_deferred_or_failed_pull_does_not_queue_success_mail(self):
        self.busy.return_value = 'training active'
        self.assertEqual(self.update()['status'], 'deferred')
        self.busy.return_value = None
        self.git(self.checkout, 'remote', 'set-url', 'origin', str(self.root / 'missing'))
        self.assertEqual(self.update()['status'], 'error')
        sender = Mock()
        self.assertTrue(upgrade_notifications.deliver_update_emails(sender))
        sender.assert_not_called()

    def test_dirty_staged_untracked_and_in_progress_are_preserved(self):
        path = self.checkout / 'code.py'
        path.write_text('LOCAL = 1\n')
        self.assertEqual(self.update()['status'], 'deferred')
        self.git(self.checkout, 'add', 'code.py')
        self.assertEqual(self.update()['status'], 'deferred')
        self.assertEqual(path.read_text(), 'LOCAL = 1\n')
        self.git(self.checkout, 'reset', '--hard', self.before)  # Test fixture only.
        extra = self.checkout / 'notes.txt'
        extra.write_text('keep me')
        self.assertEqual(self.update()['status'], 'deferred')
        extra.unlink()
        marker = self.checkout / '.git' / 'MERGE_HEAD'
        marker.write_text(self.after)
        self.assertEqual(self.update()['status'], 'deferred')
        self.assertTrue(marker.exists())
        self.assertEqual(self.git(self.checkout, 'rev-parse', 'HEAD'), self.before)

    def test_dirty_notice_is_durable_once_per_episode_and_retries(self):
        import time
        log = self.checkout / 'manual.log'
        log.write_text('private log contents')
        with patch.object(updater.time, 'time', return_value=1000):
            self.assertEqual(self.update()['reason'], 'local changes or untracked files')
        log.write_text('more private log contents')
        sender = Mock(side_effect=[False, True, True])
        with patch.object(updater.time, 'time', return_value=4599):
            self.update()
        upgrade_notifications.deliver_update_emails(sender)
        sender.assert_not_called()
        with patch.object(updater.time, 'time', return_value=4600):
            self.update()
        self.assertFalse(upgrade_notifications.deliver_update_emails(sender))
        first = sender.call_args
        self.assertTrue(upgrade_notifications.deliver_update_emails(sender))
        self.assertEqual(first, sender.call_args)
        self.assertIn('Git Update Paused', first.args[0])
        self.assertIn('?? manual.log', first.args[1])
        self.assertNotIn('private log contents', first.args[1])
        self.assertIn('Automatic checkout stays paused while local changes remain.', first.args[1])
        self.update()
        upgrade_notifications.deliver_update_emails(sender)
        self.assertEqual(sender.call_count, 2)
        # Observing a clean checkout closes the episode; recurrence can notify.
        log.unlink()
        self.assertIsNone(checkout.repository_blocker(self.checkout, time.monotonic() + 10))
        log.write_text('new episode')
        with patch.object(updater.time, 'time', return_value=100000):
            self.update()
        with patch.object(updater.time, 'time', return_value=103600):
            self.update()
        upgrade_notifications.deliver_update_emails(sender)
        self.assertEqual(sender.call_count, 3)
        self.assertNotEqual(first.kwargs['delivery_id'], sender.call_args.kwargs['delivery_id'])

    def test_legacy_dirty_notice_is_not_repeated_after_schema_upgrade(self):
        store = upgrade_mail_store.UpgradeMailStore()
        with store.connect() as db:
            db.execute('CREATE TABLE git_repository_notice '
                       '(repository TEXT PRIMARY KEY, notice_id TEXT NOT NULL)')
            db.execute('INSERT INTO git_repository_notice VALUES (?,?)',
                       (str(self.checkout.resolve()), 'already-notified'))
        git_block_notice.observe_changes(self.checkout, '?? manual.log')
        sender = Mock()
        upgrade_notifications.deliver_update_emails(sender)
        sender.assert_not_called()
        with store.connect() as db:
            self.assertIn('first_seen', [row[1] for row in db.execute('PRAGMA table_info(git_repository_notice)')])

    def test_ignored_logs_do_not_block_or_notify(self):
        import time
        (self.checkout / '.git' / 'info' / 'exclude').write_text('ignored.log\n')
        (self.checkout / 'ignored.log').write_text('runtime output')
        self.assertIsNone(checkout.repository_blocker(self.checkout, time.monotonic() + 10))
        sender = Mock()
        upgrade_notifications.deliver_update_emails(sender)
        sender.assert_not_called()

    def test_local_commit_branch_and_detached_head_never_rewritten(self):
        self.git(self.checkout, 'checkout', '-b', 'experiment')
        self.assertEqual(self.update()['status'], 'deferred')
        self.git(self.checkout, 'checkout', 'master')
        (self.checkout / 'local.py').write_text('LOCAL = True\n')
        self.git(self.checkout, 'add', 'local.py')
        self.git(self.checkout, 'commit', '-m', 'local work')
        local = self.git(self.checkout, 'rev-parse', 'HEAD')
        self.assertIn('divergent', self.update()['reason'])
        self.assertEqual(self.git(self.checkout, 'rev-parse', 'HEAD'), local)
        self.git(self.checkout, 'checkout', '--detach', local)
        self.assertEqual(self.update()['status'], 'deferred')

    def test_active_training_defers_and_finishing_allows_update(self):
        self.busy.return_value = 'training/evaluation pipeline is active'
        self.assertEqual(self.update()['status'], 'deferred')
        self.assertEqual(self.git(self.checkout, 'rev-parse', 'HEAD'), self.before)
        self.busy.return_value = None
        self.assertEqual(self.update()['status'], 'updated')

    def test_training_start_or_local_edit_during_check_is_rechecked(self):
        self.busy.side_effect = [None, 'training started']
        self.assertEqual(self.update()['reason'], 'training started')
        self.assertEqual(self.git(self.checkout, 'rev-parse', 'HEAD'), self.before)
        def edit():
            (self.checkout / 'code.py').write_text('do not overwrite\n')
            return None
        self.busy.side_effect = edit
        self.assertEqual(self.update()['status'], 'deferred')
        self.assertEqual((self.checkout / 'code.py').read_text(), 'do not overwrite\n')

    def test_ignored_local_file_is_not_overwritten_by_new_tracked_file(self):
        self.commit('.gitignore', 'secret.txt\n')
        self.git(self.checkout, 'fetch', 'origin')
        self.git(self.checkout, 'merge', '--ff-only', 'origin/master')
        (self.checkout / 'secret.txt').write_text('local secret')
        (self.source / 'secret.txt').write_text('new default')
        self.git(self.source, 'add', '-f', 'secret.txt')
        self.git(self.source, 'commit', '-m', 'track ignored file')
        self.assertEqual(self.update()['status'], 'error')
        self.assertEqual((self.checkout / 'secret.txt').read_text(), 'local secret')

    def test_hooks_do_not_run_and_environment_changes_are_reported(self):
        marker = self.root / 'hook-ran'
        hook = self.checkout / '.git/hooks/post-merge'
        hook.write_text(f'#!/bin/sh\ntouch "{marker}"\n')
        hook.chmod(0o700)
        self.commit('uv.lock', '# lock change\n')
        self.commit('configs/automation/maintenance.yaml', '# config change\n')
        result = self.update()
        self.assertEqual(result['status'], 'updated')
        self.assertTrue(any('environment synchronization' in item for item in result['follow_up']))
        self.assertFalse(any('scheduling definitions changed' in item for item in result['follow_up']))
        self.assertFalse(marker.exists())

    def test_shared_pipeline_guard_prevents_update_without_serializing_training(self):
        from src.proj.util.script.code_update_lock import training_code_guard
        with patch.object(PATH, 'runtime', self.root), patch.object(updater, 'runtime_dir', return_value=self.root / 'scheduling'):
            with training_code_guard(), training_code_guard():
                self.assertEqual(self.update()['status'], 'deferred')
                self.assertEqual(self.git(self.checkout, 'rev-parse', 'HEAD'), self.before)
            self.assertEqual(self.update()['status'], 'updated')

    def test_rewritten_remote_master_does_not_rewind_local_code(self):
        self.assertEqual(self.update()['status'], 'updated')
        self.git(self.source, 'reset', '--hard', self.before)  # Simulate upstream rewind in the fixture.
        result = self.update()
        self.assertIn(result['status'], {'error', 'deferred'})
        self.assertEqual(self.git(self.checkout, 'rev-parse', 'HEAD'), self.after)

    def test_operation_marker_notice_waits_deduplicates_and_resets(self):
        import time
        from src.ops.scheduling import git_block_notice as notices
        lock = self.checkout / '.git' / 'index.lock'
        lock.touch()
        sender = Mock(side_effect=[False, True, True])
        for now in (1000, 4599):
            with patch.object(notices.time, 'time', return_value=now):
                blocker = checkout.repository_blocker(self.checkout, time.monotonic()+10)
                assert blocker is not None
                self.assertIn('index.lock', blocker)
        upgrade_notifications.deliver_update_emails(sender)
        sender.assert_not_called()
        for now in (4600, 100000):
            with patch.object(notices.time, 'time', return_value=now):
                checkout.repository_blocker(self.checkout, time.monotonic()+10)
        self.assertFalse(upgrade_notifications.deliver_update_emails(sender))
        first = sender.call_args
        self.assertTrue(upgrade_notifications.deliver_update_emails(sender))
        self.assertEqual(first, sender.call_args)
        upgrade_notifications.deliver_update_emails(sender)
        self.assertEqual(sender.call_count, 2)
        self.assertIn('index.lock', first.args[1])
        self.assertTrue(lock.exists())
        lock.unlink()
        checkout.repository_blocker(self.checkout, time.monotonic()+10)
        # Unfinished operations share the same conservative notification policy.
        (self.checkout / '.git' / 'MERGE_HEAD').write_text(self.after)
        for now in (101000, 104600):
            with patch.object(notices.time, 'time', return_value=now):
                checkout.repository_blocker(self.checkout, time.monotonic()+10)
        upgrade_notifications.deliver_update_emails(sender)
        self.assertEqual(sender.call_count, 3)
        self.assertIn('MERGE_HEAD', sender.call_args.args[1])

    def test_timeout_uses_term_then_kill_only_if_needed(self):
        import time
        import signal
        for stubborn in (False, True):
            with self.subTest(stubborn=stubborn):
                process = Mock(pid=12345)
                timeout = subprocess.TimeoutExpired('git', 1)
                process.communicate.side_effect = ([timeout, timeout, ('', '')] if stubborn
                                                   else [timeout, ('', '')])
                popen = Mock()
                popen.return_value.__enter__ = Mock(return_value=process)
                popen.return_value.__exit__ = Mock(return_value=False)
                with patch.object(checkout.subprocess, 'Popen', popen), \
                     patch.object(checkout.os, 'killpg') as kill:
                    with self.assertRaises(updater.GitUpdateError):
                        checkout.run_git(self.checkout, ['fetch', 'SECRET-REMOTE'], time.monotonic()+1)
                self.assertEqual([call.args[1] for call in kill.call_args_list],
                                 [signal.SIGTERM, signal.SIGKILL] if stubborn else [signal.SIGTERM])
                self.assertEqual(popen.call_args.kwargs['env']['GIT_OPTIONAL_LOCKS'], '0')
                audit = (self.root / 'runtime' / 'git-timeout.json').read_text()
                self.assertNotIn('SECRET-REMOTE', audit)
                self.assertIn('KILL required' if stubborn else 'no KILL sent', audit)

    def test_network_timeout_is_bounded_and_preserves_head(self):
        original = checkout.run_git
        def timed_out(root, args, deadline, **kwargs):
            if args[0] == 'fetch':
                raise updater.GitUpdateError('Git command timed out')
            return original(root, args, deadline, **kwargs)
        with patch.object(checkout, 'run_git', side_effect=timed_out):
            result = self.update()
        self.assertEqual(result['status'], 'error')
        self.assertEqual(result['before'], self.before)
        self.assertEqual(self.git(self.checkout, 'rev-parse', 'HEAD'), self.before)

    def test_unavailable_remote_does_not_change_checkout(self):
        self.git(self.checkout, 'remote', 'set-url', 'origin', str(self.root / 'missing'))
        self.assertEqual(self.update()['status'], 'error')
        self.assertEqual(self.git(self.checkout, 'rev-parse', 'HEAD'), self.before)


class TrainingActivityTest(unittest.TestCase):
    def test_handoff_accepts_duplicate_linux_reader_records_for_the_same_process(self):
        from src.ops.scheduling import git_handoff

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            supervisor = base / 'data-maintenance' / 'supervisor.lock'
            supervisor.parent.mkdir()
            gate, code, git_worker = (base / name for name in ('gate.lock', 'git_update.lock', 'git-worker.lock'))
            for path in (supervisor, gate, code, git_worker):
                path.touch()

            def row(index: int, path: Path, mode: str, pid: int) -> str:
                info = path.stat()
                device = f'{os.major(info.st_dev):02x}:{os.minor(info.st_dev):02x}:{info.st_ino}'
                return f'{index}: FLOCK ADVISORY {mode} {pid} {device} 0 EOF'

            records = [row(1, supervisor, 'WRITE', 100), row(2, gate, 'READ', 100),
                       row(3, code, 'READ', 100), row(4, code, 'READ', 100), row(5, code, 'READ', 101),
                       row(6, git_worker, 'WRITE', 102)]
            with patch.object(Path, 'read_text', return_value='\n'.join(records)) as proc:
                self.assertEqual(git_handoff._lease_owners(base, base, 102), (100, {100, 101}))
                proc.return_value += '\n' + row(7, code, 'READ', -1)
                self.assertIsNone(git_handoff._lease_owners(base, base, 102))

    def test_git_does_not_retry_acquiring_leases_after_handoff_deadline(self):
        from src.ops.scheduling import git_handoff, maintenance_gate

        busy = maintenance_gate.MaintenanceLockBusy('occupied')
        clock = SimpleNamespace(monotonic=Mock(side_effect=(0., 0., 1.)), sleep=Mock())
        with (patch.object(updater, 'time', clock), patch.object(git_handoff, 'begin', return_value=nullcontext(1.)),
              patch.object(maintenance_gate, 'permit', side_effect=(busy, busy, nullcontext())) as permit):
            with self.assertRaisesRegex(maintenance_gate.MaintenanceLockBusy, 'occupied'):
                with updater._checkout_leases(Mock(), Path(), version_upgrade=False):
                    self.fail('Git took the leases after the handoff expired')
        self.assertEqual(permit.call_count, 2)
        clock.sleep.assert_called_once_with(.5)

    def test_full_pipeline_and_old_fit_lock_are_checked(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(PATH, 'lc_machine', Path(temp)), \
             patch.object(FitLock, 'is_held', return_value=False) as held, patch.object(maintenance_activity, 'active_runs', return_value=[]):
            history = Path(temp) / 'training_history' / 'old-run' / 'run.json'
            history.parent.mkdir(parents=True)
            data = dict(status='running', pid=os.getpid(), process_created=psutil.Process().create_time())
            history.write_text(json.dumps(data))
            blocker = maintenance_activity.training_blocker()
            assert blocker is not None
            self.assertIn('pipeline', blocker)
            data['status'] = 'success'
            history.write_text(json.dumps(data))
            self.assertIsNone(maintenance_activity.training_blocker())
            held.return_value = True
            blocker = maintenance_activity.training_blocker()
            assert blocker is not None
            self.assertIn('fit lock', blocker)
            held.return_value = False
            history.write_text('invalid json')
            blocker = maintenance_activity.training_blocker()
            assert blocker is not None
            self.assertIn('cannot be verified', blocker)


class WatchdogUpdateOrderTest(unittest.TestCase):
    def test_update_is_after_mail_and_failure_respects_five_minutes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            order = []
            jobs = [WatchdogJob('git_auto_update', 300, lambda _: (order.append('git') or JobResult(stats={'status': 'error', 'reason': 'offline'}))),
                    WatchdogJob('maintenance', 60, lambda _: (order.append('maintenance') or JobResult()))]
            with patch('src.ops.scheduling.config.installed_config', return_value=None), \
                 patch.object(upgrade_mail_store, 'runtime_dir', return_value=root), \
                 patch('src.ops.watchdog._deliver_alerts', side_effect=lambda **_: (order.append('alerts') or True)), \
                 patch('src.ops.scheduling.run_notifications.deliver_timeout_events', side_effect=lambda _: (order.append('mail') or True)):
                args: dict[str, Any] = dict(task_db=Mock(), cache=Mock(), units=[], state_path=root / 'state.json', email_sender=Mock(), jobs=jobs)
                self.assertFalse(run_watchdog(**args, now=1000))
                self.assertEqual(order, ['maintenance', 'alerts', 'mail', 'git'])
                order.clear()
                self.assertTrue(run_watchdog(**args, now=1060))
                self.assertNotIn('git', order)
                self.assertFalse(run_watchdog(**args, now=1300))

    def test_update_mail_attempted_after_pull_and_retried_on_non_update_tick(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result: dict[str, Any] = dict(status='updated', before='a' * 40, after='b' * 40, changed_files=['code.py'])
            def update(_):
                result['notification_id'] = upgrade_notifications.queue_update_email(result, root)
                return JobResult(stats=cast(dict[str, object], result))
            job = WatchdogJob('git_auto_update', 300, update)
            with patch.object(upgrade_mail_store, 'runtime_dir', return_value=root), \
                 patch('src.ops.scheduling.config.installed_config', return_value=None), \
                 patch('src.ops.watchdog._deliver_alerts', return_value=True), \
                 patch('src.ops.scheduling.run_notifications.deliver_timeout_events', return_value=True):
                send = Mock(side_effect=[False, True])
                args: dict[str, Any] = dict(task_db=Mock(), cache=Mock(), units=[], state_path=root / 'state.json', email_sender=send, jobs=[job])
                self.assertFalse(run_watchdog(**args, now=1000))
                self.assertEqual(send.call_count, 1)  # Same tick as the successful pull.
                self.assertTrue(run_watchdog(**args, now=1060))
                self.assertTrue(run_watchdog(**args, now=1120))
                self.assertEqual(send.call_count, 2)  # Retry before the next Git check.


if __name__ == '__main__':
    unittest.main()
