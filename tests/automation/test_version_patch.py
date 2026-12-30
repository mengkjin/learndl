"""Exercise migrations with real Git, subprocesses and a disposable host ledger."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext, redirect_stderr, redirect_stdout
from functools import partial
from pathlib import Path
from io import StringIO
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import portalocker

from src.ops import version_patch as version
from src.ops import patch_admission, upgrade_requests
from src.ops.scheduling import checkout, desktop_status, desktop_upgrade, upgrade_mail_store, upgrade_notifications
from src.ops.scheduling import autofix, calendar_lanes, channels, git_update, priority, runner
from src.ops.scheduling.autofix_store import Store, initialize
from src.ops.scheduling import maintenance_gate, worker_bootstrap
from src.ops.scheduling import idle_queue, idle_worklist as idle
from src.ops.scheduling.run_store import RunStore

__all__ = ['ReleaseNotesTest', 'VersionPatchTest']


class ReleaseNotesTest(unittest.TestCase):
    def test_current_release_has_a_changelog_entry(self):
        root = Path(__file__).resolve().parents[2]
        current = version.code_version(root)
        changelog = (root / 'CHANGELOG.md').read_text(encoding='utf-8')
        entries = changelog.split('\n## ')
        self.assertGreater(len(entries), 1, 'Add the current release to CHANGELOG.md')
        heading, _, body = entries[1].partition('\n')
        self.assertEqual(heading, f'v{current}')
        self.assertTrue(any(line.startswith('- ') and line[2:].strip() for line in body.splitlines()),
                        'Describe at least one release change')


class VersionPatchTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / 'project'
        self.root.mkdir()
        self.runtime = self.root.parent / 'runtime'
        self.scheduling = self.runtime / 'scheduling'
        self.scheduling.mkdir(parents=True)
        self.enterContext(patch.object(upgrade_mail_store, 'runtime_dir', side_effect=lambda: self.scheduling))
        self.git('init', '-b', 'master')
        self.git('config', 'user.name', 'Test')
        self.git('config', 'user.email', 'test@example.invalid')
        self.write('.gitignore', '/models/\n/data/\n')
        self.release('0.7.1')
        self.commit()
        self.notify = Mock()
        version.initialize(self.runtime)
        self.apply(baseline='0.7.1')

    def desktop_settings(self):
        from src.api.learndl_monitor.preferences import Preferences

        state = self.root.parent / 'console'
        state.mkdir()
        settings = Preferences(state, ())
        self.assertFalse(settings.read()['desktop_auto_upgrade'])
        settings.update({'desktop_auto_upgrade': True})
        self.enterContext(patch.object(upgrade_requests, 'execution_mode', return_value='desktop'))
        self.enterContext(patch.object(maintenance_gate, 'permit', return_value=nullcontext()))
        self.enterContext(patch('src.ops.scheduling.maintenance_activity.training_blocker', return_value=None))
        self.enterContext(patch.object(upgrade_notifications, 'queue_version_failure'))
        return state, settings

    def desktop_upstream(self):
        origin = self.root.parent / 'origin'
        self.git('clone', str(self.root), str(origin))
        self.git('remote', 'add', 'origin', str(origin))
        self.git('fetch', 'origin')
        self.git('branch', '--set-upstream-to=origin/master')
        return origin

    def commit_upstream(self, origin):
        def git(*args):
            return subprocess.check_output(['git', '-C', str(origin), *args], stderr=subprocess.DEVNULL)

        git('add', '-A')
        git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-m', 'remote')
        return git('rev-parse', 'HEAD').decode().strip()

    def test_desktop_automatic_fast_forward_and_verification_use_separate_ticks(self):
        from src.api.learndl_monitor.desktop_upgrade import enabled

        state, settings = self.desktop_settings()
        origin = self.desktop_upstream()
        (origin / version.VERSION_FILE).write_text("__version__ = '0.7.2'\n")
        target = self.commit_upstream(origin)
        head = self.git('rev-parse', 'HEAD').decode().strip()
        dirty = self.write('untracked.txt', 'preserve')
        desktop_upgrade.tick(self.root, self.scheduling, head, enabled=lambda: enabled(state))
        self.assertEqual(self.git('rev-parse', 'HEAD').decode().strip(), head)
        self.assertEqual(dirty.read_text(), 'preserve')
        dirty.unlink()
        desktop_upgrade.tick(self.root, self.scheduling, head, enabled=lambda: enabled(state))
        self.assertEqual(self.git('rev-parse', 'HEAD').decode().strip(), target)
        self.assertEqual(desktop_status.read_progress(self.scheduling)['phase'], 'checkout')
        self.assertFalse(version.status(self.root, self.runtime)['ready'])
        self.assertTrue(desktop_status.restart_blocked(self.root, self.scheduling, enabled=lambda: enabled(state)))
        settings.update({'desktop_auto_upgrade': False})
        desktop_upgrade.tick(self.root, self.scheduling, target, enabled=lambda: enabled(state))
        self.assertEqual(desktop_status.read_progress(self.scheduling)['phase'], 'disabled')
        self.assertTrue(desktop_status.restart_blocked(self.root, self.scheduling, enabled=lambda: enabled(state)))
        settings.update({'desktop_auto_upgrade': True})
        with patch.object(desktop_upgrade, '_upstream', side_effect=AssertionError('offline')):
            desktop_upgrade.tick(self.root, self.scheduling, target, enabled=lambda: enabled(state))
        self.assertTrue(version.status(self.root, self.runtime)['ready'])
        self.assertFalse(desktop_status.restart_blocked(self.root, self.scheduling, enabled=lambda: enabled(state)))

    def test_desktop_automatic_upgrade_leaves_diverged_branch_and_reports_status(self):
        from src.api.learndl_monitor.desktop_upgrade import enabled

        state, _ = self.desktop_settings()
        origin = self.desktop_upstream()
        self.write('local.txt', 'local commit')
        self.commit()
        (origin / 'remote.txt').write_text('remote commit')
        self.commit_upstream(origin)
        head = self.git('rev-parse', 'HEAD').decode().strip()
        desktop_upgrade.tick(self.root, self.scheduling, head, enabled=lambda: enabled(state))
        self.assertEqual(self.git('rev-parse', 'HEAD').decode().strip(), head)
        self.assertEqual(desktop_status.read_progress(self.scheduling)['phase'], 'deferred')
        self.assertFalse((self.root / 'remote.txt').exists())

    def test_desktop_pending_patches_wait_and_failure_is_not_retried(self):
        from src.api.learndl_monitor.desktop_upgrade import enabled

        state, settings = self.desktop_settings()
        self.release('0.7.2')
        self.patch_file('0.7.2', '001_check', 'def apply(ctx): pass\ndef verify(ctx): return False\n')
        self.commit()
        head = self.git('rev-parse', 'HEAD').decode().strip()
        with patch('src.ops.scheduling.maintenance_activity.training_blocker', return_value='Training is active'):
            desktop_upgrade.tick(self.root, self.scheduling, head, enabled=lambda: enabled(state))
        row = upgrade_requests.read(self.scheduling)
        self.assertEqual((row['phase'], row['automatic']), ('queued', True))
        self.assertEqual(version.status(self.root, self.runtime)['records'], [])
        settings.update({'desktop_auto_upgrade': False})
        upgrade_requests.desktop_tick(self.root, self.scheduling)
        self.assertEqual(version.status(self.root, self.runtime)['records'], [])
        settings.update({'desktop_auto_upgrade': True})
        desktop_upgrade.tick(self.root, self.scheduling, head, enabled=lambda: enabled(state))
        failed_request = upgrade_requests.read(self.scheduling)
        self.assertEqual(failed_request['phase'], 'failed')
        # A child can exit after the ledger records failure but before the request is updated.
        upgrade_requests._save(self.scheduling, failed_request, 'running')
        desktop_upgrade.tick(self.root, self.scheduling, head, enabled=lambda: enabled(state))
        self.assertEqual(upgrade_requests.preview(self.root, self.scheduling).get('action'), 'retry')
        desktop_upgrade.tick(self.root, self.scheduling, head, enabled=lambda: enabled(state))
        self.assertEqual(desktop_status.read_progress(self.scheduling)['phase'], 'blocked')
        self.assertEqual(len(version.status(self.root, self.runtime)['records']), 1)
        # Disabling auto-upgrade must still reconcile an orphaned attempt without applying it.
        with closing(version.connect(self.runtime)) as db, db:
            db.execute("UPDATE attempts SET status='running', error=NULL, finished=NULL")
        upgrade_requests._save(self.scheduling, failed_request, 'running')
        settings.update({'desktop_auto_upgrade': False})
        upgrade_requests.desktop_tick(self.root, self.scheduling)
        self.assertEqual(upgrade_requests.preview(self.root, self.scheduling).get('action'), 'retry')
        attempts = version.status(self.root, self.runtime)['records']
        self.assertEqual([attempt['status'] for attempt in attempts], ['interrupted'])

    def test_console_dispatches_manual_and_automatic_checks_separately(self):
        from src.api.learndl_monitor import desktop_upgrade as command, services
        from src.ops.scheduling import config

        state, settings = self.desktop_settings()
        with (patch.object(services, 'ROOT', self.root), patch.object(services, 'STATE', state),
              patch.object(config, 'runtime_dir', return_value=self.scheduling),
              patch.object(upgrade_requests, 'desktop_tick') as manual,
              patch.object(desktop_upgrade, 'tick') as automatic):
            with patch.object(sys, 'argv', ['desktop_upgrade', '--manual']):
                command.main()
            manual.assert_called_once_with(self.root, self.scheduling)
            automatic.assert_not_called()
            with patch.object(sys, 'argv', ['desktop_upgrade', 'current-head']):
                command.main()
            manual.assert_called_once()
            automatic.assert_called_once()
            self.assertEqual(automatic.call_args.args, (self.root, self.scheduling, 'current-head'))
            enabled = automatic.call_args.kwargs['enabled']
            self.assertTrue(enabled())
            settings.update({'desktop_auto_upgrade': False})
            self.assertFalse(enabled())

    def test_desktop_disabled_during_fetch_prevents_checkout(self):
        from src.api.learndl_monitor.desktop_upgrade import enabled

        state, settings = self.desktop_settings()
        origin = self.desktop_upstream()
        (origin / 'remote.txt').write_text('remote commit')
        self.commit_upstream(origin)
        head = self.git('rev-parse', 'HEAD').decode().strip()
        run_git = checkout.run_git

        def disable_after_fetch(root, args, deadline, **kwargs):
            result = run_git(root, args, deadline, **kwargs)
            if args[0] == 'fetch':
                settings.update({'desktop_auto_upgrade': False})
            return result

        with patch.object(checkout, 'run_git', side_effect=disable_after_fetch):
            desktop_upgrade.tick(self.root, self.scheduling, head, enabled=lambda: enabled(state))
        self.assertFalse(enabled(state))
        self.assertEqual(self.git('rev-parse', 'HEAD').decode().strip(), head)
        self.assertEqual(desktop_status.read_progress(self.scheduling)['phase'], 'deferred')
        self.assertFalse((self.root / 'remote.txt').exists())

    def test_desktop_automatic_upgrade_is_disabled_on_watchdog(self):
        from src.api.learndl_monitor.desktop_upgrade import enabled

        state, _ = self.desktop_settings()
        head = self.git('rev-parse', 'HEAD').decode().strip()
        with (patch.object(upgrade_requests, 'execution_mode', return_value='watchdog'),
              patch.object(checkout, 'run_git') as git):
            desktop_upgrade.tick(self.root, self.scheduling, head, enabled=lambda: enabled(state))
            git.assert_not_called()

    def use_fresh_runtime(self):
        self.runtime = self.root.parent / 'fresh-host' / 'runtime'
        self.scheduling = self.runtime / 'scheduling'
        self.scheduling.mkdir(parents=True)

    def test_monitor_request_deduplicates_and_records_zero_patch_upgrade_during_training(self):
        self.release('0.7.2')
        self.commit()
        with patch.object(upgrade_requests, 'execution_mode', return_value='desktop'):
            plan = upgrade_requests.preview(self.root, self.scheduling)
            assert 'action' in plan and 'id' in plan
            self.assertEqual((plan['action'], plan['remaining']), ('upgrade', 0))
            submit = partial(upgrade_requests.submit, self.root, self.scheduling, plan['id'])
            with ThreadPoolExecutor(max_workers=4) as workers:
                rows = list(workers.map(lambda _: submit(), range(4)))
            self.assertTrue(all(row == rows[0] for row in rows))
            self.assertEqual(rows[0]['phase'], 'queued')
            with patch.object(maintenance_gate, 'permit', return_value=nullcontext()), \
                    patch('src.ops.scheduling.maintenance_activity.training_blocker', return_value=None):
                with version.code_lease(self.scheduling, shared=True):
                    upgrade_requests.desktop_tick(self.root, self.scheduling)
                    self.assertEqual(upgrade_requests.read(self.scheduling)['phase'], 'success')
            self.assertEqual(submit()['phase'], 'success')
            self.assertTrue(version.status(self.root, self.runtime)['ready'])

    def test_empty_ledger_advances_automatically_on_each_host_with_shared_business_lock(self):
        self.git_worker(self.control())
        with (version.code_lease(self.scheduling, shared=True),
              patch.object(maintenance_gate, 'permit', side_effect=AssertionError('exclusive maintenance')),
              patch('src.ops.scheduling.maintenance_activity.training_blocker', side_effect=AssertionError('training check'))):
            for target, entry in [('0.7.2', 'desktop'), ('0.7.3', 'watchdog')]:
                self.release(target)
                self.commit()
                if entry == 'desktop':
                    upgrade_requests.desktop_tick(self.root, self.scheduling)
                else:
                    self.assertEqual(git_update._channel_update(self.root, {})['patches'], [])
                state = version.status(self.root, self.runtime)
                self.assertEqual((state['applied'], state['ready'], state['records']), (target, True, []))
            from src.proj import MACHINE
            self.release('0.7.5')
            self.commit()
            with patch.object(MACHINE, 'platform_server', False):
                self.assertEqual(git_update.check_and_update({}, root=self.root)['version'], '0.7.5')

    def test_concurrent_empty_ledger_checks_are_idempotent(self):
        self.release('0.7.2')
        self.commit()
        with version.code_lease(self.scheduling, shared=True), ThreadPoolExecutor(max_workers=4) as workers:
            results = list(workers.map(lambda _: version.advance_empty_ledger(self.root, self.runtime), range(8)))
        self.assertIn('0.7.2', results)
        self.assertIsNone(version.advance_empty_ledger(self.root, self.runtime))
        self.assertEqual(version.status(self.root, self.runtime)['records'], [])

    def test_empty_ledger_requires_verified_catalog_idle_worker_and_no_service_journal(self):
        from src.ops.patch_services import PatchServices

        self.release('0.7.2')
        with self.assertRaises(version.MigrationError):
            version.advance_empty_ledger(self.root, self.runtime)
        self.commit()
        with version.code_lease(self.scheduling):
            self.assertIsNone(version.advance_empty_ledger(self.root, self.runtime))
        journal = PatchServices(self.root, self.runtime).journal
        journal.parent.mkdir(parents=True, exist_ok=True)
        journal.write_text('{}')
        self.assertIsNone(version.advance_empty_ledger(self.root, self.runtime))
        journal.unlink()
        self.patch_file('0.7.2', '001_example', 'def apply(ctx): pass\ndef verify(ctx): return True\n')
        self.commit()
        self.assertIsNone(version.advance_empty_ledger(self.root, self.runtime))
        self.assertEqual(version.status(self.root, self.runtime)['applied'], '0.7.1')

    def test_project_upgrade_checks_installation_while_background_patch_waits_for_reader(self):
        from src.ops.scheduling import install_flow, installer

        self.git_worker(self.control())
        self.release('0.7.2')
        self.patch_file('0.7.2', '001_example', 'def apply(ctx): pass\ndef verify(ctx): return True\n')
        self.commit()
        head = self.git('rev-parse', 'HEAD').decode().strip()
        with (
            version.code_lease(self.scheduling, shared=True),
            patch.object(sys, 'argv', ['installer', 'defer', '--host', 'server', '--approved-head', head]),
            patch.object(installer, 'ROOT', self.root),
            patch.object(installer, 'runtime_dir', return_value=self.scheduling),
            patch.object(maintenance_gate, 'permit', side_effect=AssertionError('Foreground requested maintenance admission')),
            patch.object(install_flow, 'run_interactive', return_value=0) as install,
        ):
            self.assertEqual(installer.main(), 0)
            install.assert_called_once_with(deferred=True, force=False, host='server', config_dir=None,
                                            approved_head=head)
            self.assertFalse(version.status(self.root, self.runtime)['records'])
        with version.code_lease(self.scheduling, shared=True):
            self.assertEqual(git_update._channel_update(self.root, {'enabled': False})['status'], 'deferred')
        self.assertEqual(git_update._channel_update(self.root, {'enabled': False})['status'], 'ready')
        state = version.status(self.root, self.runtime)
        self.assertTrue(state['ready'])
        self.assertEqual([(r['patch'], r['status']) for r in state['records']], [('0.7.2/001', 'success')])

    def test_monitor_request_is_cancelled_on_changed_checkout(self):
        self.release('0.7.2')
        self.commit()
        with patch.object(upgrade_requests, 'execution_mode', return_value='desktop'):
            plan = upgrade_requests.preview(self.root, self.scheduling)
            assert 'id' in plan
            upgrade_requests.submit(self.root, self.scheduling, plan['id'])
            self.commit()
            execute = Mock()
            with version.code_lease(self.scheduling):
                upgrade_requests.run_requested(self.root, self.scheduling, 'desktop', execute)
            execute.assert_not_called()
            self.assertEqual(upgrade_requests.read(self.scheduling)['phase'], 'cancelled')
            new_plan = upgrade_requests.preview(self.root, self.scheduling)
            assert 'id' in new_plan
            self.assertNotEqual(new_plan['id'], plan['id'])

    def test_monitor_rejects_non_platform_managed_host_even_with_recent_worker_heartbeat(self):
        from src.ops.scheduling import config
        from src.proj import MACHINE

        self.release('0.7.2')
        self.patch_file('0.7.2', '001_example', 'def apply(ctx): pass\ndef verify(ctx): return True\n')
        self.commit()
        with (patch.object(MACHINE, 'platform_server', False),
              patch.object(git_update, 'runtime_dir', return_value=self.scheduling),
              patch.object(config, 'installed_config', return_value=None) as installed):
            desktop = upgrade_requests.preview(self.root, self.scheduling)
            assert 'id' in desktop
            installed.return_value = {'scheduler_version': 3, 'version_patch': True}
            heartbeat = git_update.check_and_update({}, root=self.root)
            self.assertEqual(heartbeat['status'], 'skipped')
            (self.scheduling / 'git-channel.json').write_text(json.dumps(dict(heartbeat, checked_at=time.time())))
            plan = upgrade_requests.preview(self.root, self.scheduling)
            self.assertEqual(plan.get('blocker'), 'watchdog_host_unsupported')
            self.assertNotIn('id', plan)
            with self.assertRaises(ValueError):
                upgrade_requests.submit(self.root, self.scheduling, desktop['id'])
            self.assertFalse(upgrade_requests.read(self.scheduling))
            with patch.object(MACHINE, 'platform_server', True):
                (self.scheduling / 'git-channel.json').write_text(json.dumps(dict(status='up_to_date', checked_at=time.time())))
                valid = upgrade_requests.preview(self.root, self.scheduling)
                assert 'id' in valid
                upgrade_requests.submit(self.root, self.scheduling, valid['id'])
            # Existing watchdog requests on a now-ineligible host must also leave the queue.
            upgrade_requests.desktop_tick(self.root, self.scheduling)
            self.assertEqual(upgrade_requests.read(self.scheduling)['phase'], 'cancelled')

    def test_monitor_mode_change_requires_new_confirmation_and_releases_queued_warning(self):
        from src.api.web.warnings import _collect

        self.release('0.7.2')
        self.patch_file('0.7.2', '001_example', 'def apply(ctx): pass\ndef verify(ctx): return True\n')
        self.commit()
        with (patch.object(upgrade_requests, 'execution_mode', return_value='desktop') as mode,
              patch.object(upgrade_requests, 'watchdog_blocker', return_value=None)):
            desktop = upgrade_requests.preview(self.root, self.scheduling)
            assert 'id' in desktop
            mode.return_value = 'watchdog'
            with self.assertRaises(ValueError):
                upgrade_requests.submit(self.root, self.scheduling, desktop['id'])
            mode.return_value = 'desktop'
            upgrade_requests.submit(self.root, self.scheduling, desktop['id'])
            mode.return_value = 'watchdog'
            upgrade_requests.desktop_tick(self.root, self.scheduling)
            row = upgrade_requests.read(self.scheduling)
            self.assertEqual((row['phase'], row['reason']), ('cancelled', 'execution_mode_changed'))
            self.assertIn('upgrade', [solution['id'] for solution in _collect(self.root, self.runtime)[0]['solutions']])
            with self.assertRaises(ValueError):
                upgrade_requests.submit(self.root, self.scheduling, desktop['id'])
            replacement = upgrade_requests.preview(self.root, self.scheduling)
            assert 'id' in replacement
            self.assertNotEqual(replacement['id'], desktop['id'])
            queued = upgrade_requests.submit(self.root, self.scheduling, replacement['id'])
            self.assertEqual((queued['phase'], queued['mode']), ('queued', 'watchdog'))
            # A change after the worker's pending check must still invalidate its authorization.
            mode.return_value = 'desktop'
            execute = Mock()
            upgrade_requests.run_requested(self.root, self.scheduling, 'watchdog', execute)
            execute.assert_not_called()
            self.assertEqual(upgrade_requests.read(self.scheduling)['phase'], 'cancelled')

    def test_monitor_keeps_running_request_with_original_worker_on_mode_change(self):
        self.release('0.7.2')
        self.commit()
        with patch.object(upgrade_requests, 'execution_mode', return_value='desktop') as mode:
            plan = upgrade_requests.preview(self.root, self.scheduling)
            assert 'id' in plan
            row = upgrade_requests.submit(self.root, self.scheduling, plan['id'])
            with version.code_lease(self.scheduling) as fd:
                def execute(retry):
                    mode.return_value = 'watchdog'
                    preview = upgrade_requests.preview(self.root, self.scheduling)
                    self.assertNotIn('id', preview)
                    self.assertEqual(preview.get('request', {}).get('phase'), 'running')
                    self.assertIsNone(upgrade_requests.pending(self.root, self.scheduling, 'watchdog'))
                    return version.apply_pending(self.root, self.runtime, pass_fds=(fd,), notify=self.notify, retry=retry)

                upgrade_requests.run_requested(self.root, self.scheduling, 'desktop', execute)
            finished = upgrade_requests.read(self.scheduling)
            self.assertEqual((finished['phase'], finished['id']), ('success', row['id']))

    def test_monitor_watchdog_retry_uses_existing_worker_even_with_git_fetch_disabled(self):
        self.release('0.7.2')
        self.patch_file('0.7.2', '001_retry', """def apply(ctx):
    if not (ctx.root / 'data' / 'ready').exists():
        raise ValueError('Waiting for fixture')
def verify(ctx): return True
""")
        self.commit()
        self.assertEqual(self.apply()['status'], 'blocked')
        self.write('data/ready', '')
        self.git_worker(self.control())
        with patch.object(upgrade_requests, 'execution_mode', return_value='watchdog'), \
                patch.object(upgrade_requests, 'watchdog_blocker', return_value=None):
            plan = upgrade_requests.preview(self.root, self.scheduling)
            assert 'action' in plan and 'id' in plan
            self.assertEqual(plan['action'], 'retry')
            first = upgrade_requests.submit(self.root, self.scheduling, plan['id'])
            self.assertEqual(git_update._channel_update(self.root, {'enabled': False})['status'], 'ready')
            second = upgrade_requests.submit(self.root, self.scheduling, plan['id'])
            self.assertEqual(first['id'], second['id'])
            self.assertEqual(second['phase'], 'success')
        self.assertEqual(len(version.status(self.root, self.runtime)['records']), 2)

    def git(self, *args):
        return subprocess.check_output(['git', '-C', str(self.root), *args], stderr=subprocess.DEVNULL)

    def write(self, name, body):
        file = self.root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(body)
        return file

    def release(self, number):
        self.write(version.VERSION_FILE, f'__version__ = {number!r}\n')

    def commit(self):
        self.git('add', '-A')
        self.git('commit', '--allow-empty', '-m', 'test')

    def patch_file(self, release, name, body):
        return self.write(f'{version.PATCH_DIRECTORY}/{release}/{name}.py', body)

    def apply(self, **kwargs):
        with version.code_lease(self.scheduling) as fd:
            return version.apply_pending(self.root, self.runtime, pass_fds=(fd,), notify=self.notify, **kwargs)

    def control(self):
        control = self.root.parent / 'control'
        initialize(control, self.root)
        for group in channels.GROUPS:
            (control / f'channel-{group}.lock').touch()
        (control / 'reservation.lock').touch()
        store = Store(control)
        priority.initialize(store)
        channels.initialize(store)
        return store

    def git_worker(self, store):
        config = {'scheduler_version': 3, 'version_patch': True}
        self.enterContext(patch.object(git_update, 'runtime_dir', return_value=self.scheduling))
        self.enterContext(patch('src.ops.scheduling.maintenance_activity.training_blocker', return_value=None))
        self.enterContext(patch('src.ops.scheduling.maintenance_gate.permit', side_effect=lambda **_: nullcontext()))
        self.enterContext(patch('src.ops.scheduling.autofix_store.state_dir', return_value=store.directory))
        self.enterContext(patch('src.ops.scheduling.config.installed_config', return_value=config))
        self.enterContext(patch.object(priority, 'enabled', return_value=True))

    def _experiment(self, origin, name, filename, body, *, undo=None, tamper=False):
        from src.shared.experimental_version import MANIFEST

        def git(*args):
            return self.git('-C', str(origin), *args).decode().strip()

        path = origin / MANIFEST
        data = json.loads(path.read_text()) if path.exists() else {
            'base_version': version.code_version(origin), 'history': []}
        (origin / filename).write_text(body)
        git('add', filename)
        entry = dict(id=name, parent=git('rev-parse', 'HEAD'), changes={filename: git('rev-parse', ':' + filename)})
        if undo:
            entry['reverts'] = undo
        if tamper:
            (origin / filename).write_text(body + 'unexpected')
        data['history'].append(entry)
        data['experimental_revision'] = len(data['history'])
        path.write_text(json.dumps(data))
        return self.commit_upstream(origin)

    def test_experimental_release_rehearsal_and_forward_undo(self):
        from src.ops.tasks.patch_progress import project_snapshot
        from src.shared.experimental_version import MANIFEST
        self.git_worker(self.control())
        self.release('0.8.2')
        self.write('original.txt', 'before')
        self.commit()
        self.apply()
        origin = self.desktop_upstream()
        options = {'enabled': True}
        self.enterContext(patch.object(git_update, '_installation_summary', return_value='unchanged'))
        self.enterContext(patch.object(upgrade_notifications, 'queue_update_email', return_value='test'))

        def pull(kind, full, base='0.8.2'):
            updated = git_update._channel_update(self.root, options)
            self.assertEqual(updated['status'], 'updated', updated)
            self.assertEqual(updated['upgrade_kind'], kind)
            verified = git_update._channel_update(self.root, options, verify_only=True)
            self.assertEqual(verified['status'], 'verified', verified)
            self.assertEqual(verified['full_version'], full)
            state = version.status(self.root, self.runtime)
            self.assertEqual((state['applied'], state['target'], state['pending']), (base, base, []))
            snapshot = project_snapshot(self.root, self.runtime)
            self.assertEqual(snapshot.get('full_version'), full)
            upstream = snapshot.get('upstream')
            assert upstream is not None
            self.assertEqual(upstream.get('full_version'), full)
            self.assertEqual(upstream.get('version'), base)

        self._experiment(origin, 'one', 'original.txt', 'changed')
        pull('experimental', '0.8.2.1')
        self._experiment(origin, 'two', 'second.txt', 'preserve second')
        pull('experimental', '0.8.2.2')
        (origin / 'human.txt').write_text('manual change')
        manual = self.commit_upstream(origin)
        pull('ordinary', '0.8.2.2')
        self._experiment(origin, 'undo-one', 'original.txt', 'before', undo='one')
        pull('experimental', '0.8.2.3')
        self.assertEqual(self.git('rev-parse', 'HEAD^').decode().strip(), manual)
        self.assertEqual((self.root / 'original.txt').read_text(), 'before')
        self.assertEqual((self.root / 'human.txt').read_text(), 'manual change')
        self.assertEqual((self.root / 'second.txt').read_text(), 'preserve second')
        (origin / MANIFEST).unlink()
        (origin / version.VERSION_FILE).write_text("__version__ = '0.8.3'\n")
        self.commit_upstream(origin)
        pull('formal', '0.8.3', '0.8.3')
        (origin / version.VERSION_FILE).write_text("__version__ = '0.8.4'\n")
        self.commit_upstream(origin)
        self._experiment(origin, 'next', 'next.txt', 'next')
        pull('formal', '0.8.4.1', '0.8.4')
        self._experiment(origin, 'another', 'next.txt', 'another revision')
        self._experiment(origin, 'final', 'next.txt', 'final revision')
        pull('experimental', '0.8.4.3', '0.8.4')

    def test_experiment_rejects_unverified_changes_before_training_request(self):
        from src.shared.experimental_version import MANIFEST
        self.git_worker(self.control())
        origin = self.desktop_upstream()
        before = self.git('rev-parse', 'HEAD')
        self.enterContext(patch.object(upgrade_notifications, 'queue_update_email', side_effect=AssertionError))
        for mode in ('mixed', 'tamper', 'extra', 'missing', 'baseline', 'downgrade', 'reset', 'parent',
                     'migration', 'patch_ledger', 'patch_admission'):
            with self.subTest(mode=mode):
                self.git('-C', str(origin), 'reset', '--hard', before.decode().strip())
                if mode == 'mixed':
                    (origin / 'unrelated').write_text('human')
                    self.commit_upstream(origin)
                if mode == 'extra':
                    (origin / 'unrelated').write_text('extra')
                name = f'{version.PATCH_DIRECTORY}/0.7.1/001_test.py' if mode == 'migration' else 'test.txt'
                if mode in {'patch_ledger', 'patch_admission'}:
                    name = f'src/ops/{mode}.py'
                (origin / name).parent.mkdir(exist_ok=True, parents=True)
                self._experiment(origin, 'one', name, 'one', tamper=mode == 'tamper')
                path = origin / MANIFEST
                data = json.loads(path.read_text())
                if mode == 'missing':
                    data['experimental_revision'] = 3
                if mode == 'baseline':
                    data['base_version'] = '0.7.5'
                if mode == 'parent':
                    data['history'][0]['parent'] = '0' * 40
                if mode in ('missing', 'baseline', 'parent'):
                    path.write_text(json.dumps(data))
                    self.commit_upstream(origin)
                if mode in ('reset', 'downgrade'):
                    path.unlink()
                    if mode == 'downgrade':
                        (origin / version.VERSION_FILE).write_text("__version__ = '0.7.0'\n")
                    self.commit_upstream(origin)
                result = git_update._channel_update(self.root, {'enabled': True})
                self.assertEqual(result['status'], 'blocked', result)
                self.assertFalse((self.scheduling / 'training-git-request.json').exists())
                self.assertEqual(self.git('rev-parse', 'HEAD'), before)

    def test_experimental_undo_does_not_overwrite_a_manual_edit(self):
        self.git_worker(self.control())
        origin = self.desktop_upstream()
        options = {'enabled': True}
        with patch.object(upgrade_notifications, 'queue_update_email', return_value='test'):
            self._experiment(origin, 'one', 'file.txt', 'first')
            self.assertEqual(git_update._channel_update(self.root, options)['status'], 'updated')
            self.assertEqual(git_update._channel_update(self.root, options, verify_only=True)['status'], 'verified')
            (origin / 'file.txt').write_text('manually corrected')
            self.commit_upstream(origin)
            self.assertEqual(git_update._channel_update(self.root, options)['status'], 'updated')
            self.assertEqual(git_update._channel_update(self.root, options, verify_only=True)['status'], 'verified')
            self._experiment(origin, 'undo-one', 'file.txt', 'wrong', undo='one')
            result = git_update._channel_update(self.root, options)
        self.assertEqual(result['status'], 'blocked', result)
        self.assertIn('conflicts', result['reason'])
        self.assertEqual((self.root / 'file.txt').read_text(), 'manually corrected')

    def test_experimental_checkout_requires_matching_version_after_restart(self):
        store = self.control()
        self.git_worker(store)
        origin = self.desktop_upstream()
        self._experiment(origin, 'one', 'one.txt', 'one')
        options = {'enabled': True}
        with patch.object(upgrade_notifications, 'queue_update_email', return_value='test'):
            result = git_update._channel_update(self.root, options)
        self.assertEqual(result['status'], 'updated', result)
        pending = priority.read(store)
        priority.write(store, dict(pending, full_version='0.7.1.99'))
        with patch('time.time', return_value=time.time() + 7200):
            self.assertEqual(git_update._channel_update(self.root, options, verify_only=True)['status'], 'blocked')
        self.assertIsNotNone(channels.checkout_blocker(store, 'data'))
        priority.write(store, pending)
        verifier = '''
from pathlib import Path
import sys
from unittest.mock import patch
from src.ops.scheduling import git_update, priority, upgrade_notifications, upgrade_mail_store
root, runtime, control = map(Path, sys.argv[1:])
with (patch.object(git_update, 'runtime_dir', return_value=runtime),
      patch.object(upgrade_mail_store, 'runtime_dir', return_value=runtime),
      patch('src.ops.scheduling.maintenance_activity.training_blocker', return_value=None),
      patch.object(upgrade_notifications, 'publish_verified_update'),
      patch('src.ops.scheduling.autofix_store.state_dir', return_value=control),
      patch('src.ops.scheduling.maintenance_gate.state_dir', return_value=control),
      patch('src.ops.scheduling.config.installed_config', return_value={'scheduler_version': 3}),
      patch('src.ops.scheduling.install_request.reconcile', return_value={}),
      patch.object(priority, 'enabled', return_value=True)):
    result = git_update._channel_update(root, {'enabled': True}, verify_only=True)
    assert result['status'] == 'verified' and result['full_version'] == '0.7.1.1', result
'''
        subprocess.run([sys.executable, '-c', verifier, self.root, self.scheduling, store.directory],
                       check=True, timeout=35)
        self.assertEqual(priority.read(store)['phase'], 'idle')
        self.assertIsNone(channels.checkout_blocker(store, 'data'))

    def test_model_rename_and_data_move_across_versions(self):
        self.release('0.7.11')
        self.write('models/example.json', '{"old": 4}')
        self.write('data/old/item', 'payload')
        self.patch_file('0.7.2', '001_rename', """
import json

def apply(ctx):
    path = ctx.root / 'models/example.json'
    raw = path.read_text()
    config = json.loads(raw)
    if 'old' in config and 'new' not in config:
        (ctx.backup_dir / path.name).write_text(raw)
        config['new'] = config.pop('old')
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(config))
        temp.replace(path)

def verify(ctx):
    return json.loads((ctx.root / 'models/example.json').read_text()) == {'new': 4}
""")
        self.patch_file('0.7.10', '001_move', """
def apply(ctx):
    assert ctx.source_version == '0.7.2'
    (ctx.root / 'data/old').rename(ctx.root / 'data/new')

def verify(ctx):
    return (ctx.root / 'data/new/item').read_text() == 'payload'
""")
        self.commit()
        self.assertIsNone(version.admission_reason(self.root, self.runtime))
        self.assertTrue(version.needs_migration(self.root, self.runtime))
        with redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()) as progress:
            result = self.apply()
        self.assertFalse(stdout.getvalue())
        lines = progress.getvalue().splitlines()
        self.assertEqual(len(lines), 5)
        self.assertIn('[1/2] Applying version patch 0.7.2/001', lines[0])
        self.assertIn('[1/2] Verified version patch 0.7.2/001', lines[1])
        self.assertIn('[2/2] Applying version patch 0.7.10/001', lines[2])
        self.assertIn('[2/2] Verified version patch 0.7.10/001', lines[3])
        self.assertIn('Data version 0.7.11', lines[4])
        self.assertEqual(result['patches'], ['0.7.2/001', '0.7.10/001'])
        self.assertEqual(result['version'], '0.7.11')
        self.assertEqual(self.apply()['patches'], [])
        self.assertIsNone(version.admission_reason(self.root, self.runtime))
        self.assertEqual(len(version.status(self.root, self.runtime)['records']), 2)
        self.assertEqual(len(list(version.ledger_path(self.runtime).parent.glob('attempts/*/backup/example.json'))), 1)

        sender = Mock(side_effect=[False, True])
        with patch.object(upgrade_mail_store, 'runtime_dir', return_value=self.scheduling):
            self.assertFalse(upgrade_notifications.deliver_update_emails(sender))
            self.assertTrue(upgrade_notifications.deliver_update_emails(sender))
            self.assertTrue(upgrade_notifications.deliver_update_emails(sender))
        self.assertEqual(sender.call_count, 2)
        self.assertEqual(sender.call_args_list[0], sender.call_args_list[1])
        self.assertIn('Data version: 0.7.1 -> 0.7.11', sender.call_args.args[1])
        self.assertIn('Verified patches (2):\n- 0.7.2/001\n- 0.7.10/001', sender.call_args.args[1])

    def test_incomplete_batch_only_notifies_success_after_retry(self):
        self.release('0.7.2')
        script = 'def apply(ctx): pass\ndef verify(ctx): return %s\n'
        self.patch_file('0.7.2', '001_first', script % 'True')
        second = self.patch_file('0.7.2', '002_second', script % 'False')
        self.commit()
        self.assertEqual(self.apply()['status'], 'blocked')
        enqueue = Mock()
        upgrade_mail_store.queue_completed_batches(self.runtime, enqueue)
        enqueue.assert_not_called()

        second.write_text(script % 'True')
        self.commit()
        self.assertEqual(self.apply(retry='0.7.2/002')['patches'], ['0.7.2/002'])
        enqueue.side_effect = OSError('mail store unavailable')
        with self.assertRaisesRegex(OSError, 'mail store unavailable'):
            upgrade_mail_store.queue_completed_batches(self.runtime, enqueue)
        enqueue.side_effect = None
        upgrade_mail_store.queue_completed_batches(self.runtime, enqueue)
        upgrade_mail_store.queue_completed_batches(self.runtime, enqueue)
        self.assertEqual(enqueue.call_count, 2)
        self.assertEqual(enqueue.call_args_list[0], enqueue.call_args_list[1])
        self.assertEqual(json.loads(enqueue.call_args.args[1])['patches'], ['0.7.2/002'])

    def test_monitor_publishes_while_exclusive_then_reports_failure_and_retry(self):
        from src.ops.tasks import patch_progress
        from src.ops.tasks.log_handoff import task_key
        from src.ops.artifact_exchange import share
        from src.shared.file_ops import atomic_json

        self.release('0.7.2')
        script = self.patch_file('0.7.2', '001_wait', """
import time
from src.ops.console import logger
def apply(ctx):
    logger.info('older output %s', 'x' * 20000)
    logger.info('Copied batch 3/8')
    while not (ctx.backup_dir / 'heartbeat-seen').exists():
        time.sleep(.01)
def verify(ctx): return False
""")
        self.write(f'{version.PATCH_DIRECTORY}/0.7.2/timeouts.json', json.dumps({script.name: 5}))
        self.commit()
        shared = self.root.parent / 'shared'
        config = self.root.parent / 'exchange.json'
        atomic_json(config, dict(enabled=True, role='publisher', source_host='test host', shared_root=str(shared)))
        atomic_json(self.scheduling / 'installed.json', {'watchdog': {'jobs': {'remote_monitor': {'enabled': True}}}})
        path = shared / 'runtime' / task_key('test host') / patch_progress.FILENAME
        pulses = []

        def write(destination, packet):
            atomic_json(destination, packet)
            if packet['status'] == 'running':
                pulses.append(json.loads(path.read_text()))
                if 'Copied batch 3/8' in packet.get('output_tail', ''):
                    attempt_dir, = (version.ledger_path(self.runtime).parent / 'attempts').iterdir()
                    (attempt_dir / 'backup' / 'heartbeat-seen').touch()

        with patch.dict(os.environ, LEARNDL_ARTIFACT_CONFIG=str(config)), \
             patch.object(version, 'MONITOR_INTERVAL', .1), patch.object(share, 'atomic_json', side_effect=write):
            self.assertEqual(self.apply()['status'], 'blocked')
            self.assertGreaterEqual(len(pulses), 2)
            excerpt = pulses[-1]['output_tail']
            self.assertIn('Copied batch 3/8', excerpt)
            self.assertNotIn('older output', excerpt)
            self.assertLessEqual(len(excerpt.encode()), 16384)
            self.assertGreater(pulses[1]['sampled_at'], pulses[0]['sampled_at'])
            self.assertEqual((pulses[0]['applied'], pulses[0]['target'], pulses[0]['patch'], pulses[0]['remaining']),
                             ('0.7.1', '0.7.2', '0.7.2/001', 1))
            failure = json.loads(path.read_text())
            self.assertEqual(failure['status'], 'failed')
            self.assertIn('verification did not return True', failure['error'])
            script.write_text('def apply(ctx): pass\ndef verify(ctx): return True\n')
            self.commit()
            self.assertEqual(self.apply(retry='0.7.2/001')['status'], 'ready')
            self.assertEqual(pulses[-1]['attempt'], 2)
            final = json.loads(path.read_text())
            self.assertEqual((final['status'], final['applied'], final['remaining']), ('ready', '0.7.2', 0))

    def test_failed_verification_blocks_until_retry_and_keeps_attempts(self):
        self.release('0.7.2')
        source = """
def apply(ctx):
    path = ctx.root / 'data/written'
    path.parent.mkdir(exist_ok=True)
    path.write_text('done')

def verify(ctx):
    return %s
"""
        path = self.patch_file('0.7.2', '001_apply', source % 'False')
        self.commit()
        self.assertEqual(self.apply()['status'], 'blocked')
        self.assertIsNotNone(version.admission_reason(self.root, self.runtime))
        self.assertEqual(self.apply()['status'], 'blocked')
        self.assertEqual(self.notify.call_args_list[0], self.notify.call_args_list[1])
        path.write_text(source % "(ctx.root / 'data/written').read_text() == 'done'")
        self.commit()
        self.assertEqual(self.apply(retry='0.7.2/001')['status'], 'ready')
        records = version.status(self.root, self.runtime)['records']
        self.assertEqual([row['status'] for row in records], ['failed', 'success'])
        self.assertNotEqual(records[0]['digest'], records[1]['digest'])
        path.unlink()
        self.assertIn('Successful patch changed or disappeared', version.admission_reason(self.root, self.runtime) or '')

    def test_published_0714_followup_is_pending_once_after_001(self):
        self.release('0.7.14')
        body = 'def apply(ctx): pass\ndef verify(ctx): return True\n'
        self.patch_file('0.7.14', '001_first', body)
        self.commit()
        self.assertEqual(self.apply()['patches'], ['0.7.14/001'])
        self.patch_file('0.7.14', '002_rebuild_sellside_model_tests', body)
        self.commit()
        self.assertTrue(version.needs_migration(self.root, self.runtime))
        self.assertEqual(self.apply()['patches'], ['0.7.14/002'])
        self.assertFalse(version.needs_migration(self.root, self.runtime))
        self.assertEqual(self.apply()['patches'], [])
        self.patch_file('0.7.14', '003_unreviewed', body)
        self.commit()
        self.assertIn('already applied', version.admission_reason(self.root, self.runtime) or '')

    def test_daily_model_retest_after_0728_already_applied(self):
        self.release('0.7.28')
        body = 'def apply(ctx): pass\ndef verify(ctx): return True\n'
        self.patch_file('0.7.28', '001_training_metrics', body)
        self.commit()
        self.assertEqual(self.apply()['patches'], ['0.7.28/001'])
        self.patch_file('0.7.28', '002_retest_daily_models', body)
        self.commit()
        self.assertEqual(self.apply()['patches'], ['0.7.28/002'])
        self.patch_file('0.7.28', '003_convert_model_reports', body)
        self.commit()
        self.assertEqual(self.apply()['patches'], ['0.7.28/003'])
        self.patch_file('0.7.28', '004_reconcile_retested_reports', body)
        self.commit()
        self.assertEqual(self.apply()['patches'], ['0.7.28/004'])
        self.assertEqual(self.apply()['patches'], [])

    def test_interruption_between_patches_of_same_version_requires_completion(self):
        self.release('0.7.2')
        for name in ('001_first', '002_second'):
            self.patch_file('0.7.2', name, 'def apply(ctx): pass\ndef verify(ctx): return True\n')
        self.commit()
        with (patch.object(version.logger, 'info', side_effect=[None, KeyboardInterrupt]),
              self.assertRaises(KeyboardInterrupt)):
            self.apply()
        self.assertIsNone(version.status(self.root, self.runtime)['failed'])
        self.assertIn('partially applied', version.admission_reason(self.root, self.runtime) or '')
        self.assertEqual(self.apply()['patches'], ['0.7.2/002'])
        self.assertIsNone(version.admission_reason(self.root, self.runtime))

    def script_control(self, control):
        self.enterContext(patch.object(maintenance_gate, 'ROOT', self.root))
        self.enterContext(patch.object(maintenance_gate, 'state_dir', return_value=control))
        self.enterContext(patch.object(priority, 'enabled', return_value=True))
        self.enterContext(patch.object(channels, 'enabled', return_value=True))
        self.enterContext(patch('src.ops.scheduling.config.installed_config', return_value={'version_patch': True}))
        self.enterContext(patch('src.ops.scheduling.config.runtime_dir', return_value=self.scheduling))
        self.enterContext(patch('src.ops.scheduling.install_request.directory', return_value=control.parent / 'installation'))

    def test_manual_script_stops_on_failed_patch_and_restarts_after_repair(self):
        control = self.control().directory
        self.script_control(control)
        self.release('0.7.2')
        path = self.patch_file('0.7.2', '001_check', 'def apply(ctx): pass\ndef verify(ctx): return False\n')
        self.commit()
        with redirect_stderr(StringIO()) as pending, maintenance_gate.script_permit():
            self.assertIn('pending (0.7.1 -> 0.7.2)', pending.getvalue())
            self.assertTrue(version.needs_migration(self.root, self.runtime))
        self.assertEqual(self.apply()['status'], 'blocked')
        head = self.git('rev-parse', 'HEAD').decode().strip()
        priority.write(Store(control), {'phase': 'blocked', 'target': head, 'last_completed': 0,
                                       'version_verified': True, 'version_verified_head': head})
        with (redirect_stderr(StringIO()) as waiting,
              patch.object(maintenance_gate.time, 'sleep', side_effect=AssertionError('terminal failure slept')),
              self.assertRaises(maintenance_gate.ScriptStartDeferred) as stopped,
              maintenance_gate.script_permit()):
            self.fail('Failed migration admitted a manual script')
        self.assertEqual(stopped.exception.code, 75)
        self.assertIn('Script not started', waiting.getvalue())
        self.assertIn('retry 0.7.2/001', waiting.getvalue())
        self.assertIn('patch.log', waiting.getvalue())
        self.assertFalse(list(control.glob('waiting-*.json')))
        path.write_text('def apply(ctx): pass\ndef verify(ctx): return True\n')
        self.commit()
        self.assertEqual(self.apply(retry='0.7.2/001')['status'], 'ready')
        priority.write(Store(control), {'phase': 'idle', 'last_completed': 0})
        with maintenance_gate.script_permit():
            self.assertTrue(version.has_code_lease())

    def test_foreground_waiter_does_not_hold_leases_after_patch_failure(self):
        control = self.control().directory
        self.script_control(control)
        self.release('0.7.2')
        self.patch_file('0.7.2', '001_check', 'def apply(ctx): pass\ndef verify(ctx): return False\n')
        self.commit()
        script = '''
import sys
from pathlib import Path
from unittest.mock import patch
from src.ops.scheduling import channels, config, maintenance_gate, priority
from src.ops.tasks import ScriptTool

root, control, scheduling = map(Path, sys.argv[1:])
with (patch.object(maintenance_gate, 'ROOT', root), patch.object(maintenance_gate, 'state_dir', return_value=control),
      patch.object(config, 'runtime_dir', return_value=scheduling),
      patch.object(config, 'installed_config', return_value={'version_patch': True}),
      patch.object(channels, 'enabled', return_value=True), patch.object(priority, 'enabled', return_value=True),
      patch('src.ops.scheduling.install_request.directory', return_value=control.parent / 'installation')):
    tool = ScriptTool('patch_admission_fixture')

    @tool
    def main():
        (root / 'business-started').touch()

    with patch.object(tool, '_new_backend_recorder', side_effect=AssertionError('recorder opened before admission')):
        main()
'''
        with version.code_lease(self.scheduling) as fd:
            process = subprocess.Popen([sys.executable, '-c', script, str(self.root), str(control), str(self.scheduling)],
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            self.addCleanup(process.communicate, timeout=5)
            self.addCleanup(lambda: process.kill() if process.poll() is None else None)
            waiter = control / f'waiting-{process.pid}.json'
            until = time.monotonic() + 15
            while not waiter.exists():
                self.assertLess(time.monotonic(), until, 'foreground script did not enter maintenance wait')
                self.assertIsNone(process.poll())
                time.sleep(.02)
            # The waiter was blocked by the code lease alone and released the
            # maintenance gate before it parked.
            with maintenance_gate.permit(exclusive=True, blocking=False, task_class='git'):
                result = version.apply_pending(self.root, self.runtime, pass_fds=(fd,), notify=self.notify)
                self.assertEqual(result['status'], 'blocked')
        _, stderr = process.communicate(timeout=10)
        self.assertEqual(process.returncode, 75, stderr)
        self.assertIn('Waiting for maintenance access', stderr)
        self.assertIn('Script not started: Version patch 0.7.2/001 (failed)', stderr)
        self.assertFalse((self.root / 'business-started').exists())
        self.assertFalse(waiter.exists())
        with maintenance_gate.permit(exclusive=True, blocking=False, task_class='git'), version.code_lease(self.scheduling):
            pass

    def test_cancelled_foreground_wait_removes_its_marker(self):
        control = self.control().directory
        self.script_control(control)
        with (portalocker.Lock(control / 'gate.lock', mode='r+'),
              patch.object(maintenance_gate.time, 'sleep', side_effect=KeyboardInterrupt),
              self.assertRaises(KeyboardInterrupt), maintenance_gate.script_permit()):
            self.fail('Script started during maintenance')
        self.assertFalse(list(control.glob('waiting-*.json')))

    def test_borrowed_shared_code_lease_never_enters_foreground_wait(self):
        control = self.control().directory
        self.script_control(control)
        with (maintenance_gate.permit(exclusive=True, blocking=False, task_class='git', directory=control),
              version.code_lease(self.scheduling, shared=True),
              patch.object(maintenance_gate, '_depth') as depth,
              patch.object(maintenance_gate.time, 'sleep', side_effect=AssertionError('borrowed lease waited'))):
            depth.get.return_value = 0  # Independent script entry with an external code lease.
            with self.assertRaises(maintenance_gate.ScriptStartDeferred) as stopped, maintenance_gate.script_permit():
                self.fail('Borrowed lease entered business work while maintenance was busy')
            self.assertEqual(stopped.exception.code, 75)
            self.assertFalse(list(control.glob('waiting-*.json')))

    def test_timeout_and_interrupted_worker_preserve_evidence(self):
        self.release('0.7.2')
        self.patch_file('0.7.2', '001_sleep', 'import time\ndef apply(ctx): time.sleep(60)\ndef verify(ctx): return True\n')
        self.write(f'{version.PATCH_DIRECTORY}/0.7.2/timeouts.json', '{"001_sleep.py": 1}')
        self.commit()
        self.assertIn('exceeded its 1s', self.apply()['reason'])
        with closing(version.connect(self.runtime)) as db, db:
            db.execute("UPDATE attempts SET status='running', error=NULL, finished=NULL")
        from src.ops.tasks.patch_progress import snapshot
        progress = snapshot(self.root, self.runtime)
        if progress is None:
            self.fail('Missing progress snapshot for unreconciled patch')
        self.assertEqual(progress['status'], 'unconfirmed')
        self.assertIn('manual retry', self.apply()['reason'])
        self.assertEqual(self.notify.call_args.args[0]['status'], 'interrupted')
        progress = snapshot(self.root, self.runtime)
        if progress is None:
            self.fail('Missing progress snapshot after patch reconciliation')
        self.assertEqual(progress['status'], 'interrupted')

    def test_version_local_support_is_verified_and_is_not_an_entrypoint(self):
        self.release('0.7.2')
        support = self.patch_file('0.7.2', 'support/helper', 'VALUE = "verified"\n')
        self.patch_file('0.7.2', '001_use_support', """
from src.ops.version_patch import load_patch_support

def apply(ctx):
    helper = load_patch_support('0.7.2', 'helper', root=ctx.root)
    (ctx.root / 'proof.txt').write_text(helper.VALUE)

def verify(ctx):
    return (ctx.root / 'proof.txt').read_text() == 'verified'
""")
        self.commit()
        support.write_text('VALUE = "modified"\n')
        with self.assertRaisesRegex(version.MigrationError, 'Patch input differs from committed source'):
            self.apply()
        self.assertFalse((self.root / 'proof.txt').exists())
        support.write_text('VALUE = "verified"\n')
        self.assertEqual(self.apply()['patches'], ['0.7.2/001'])
        self.assertEqual((self.root / 'proof.txt').read_text(), 'verified')

    def test_committed_patch_hidden_by_working_tree_deletion_is_not_skipped(self):
        self.release('0.7.2')
        path = self.patch_file('0.7.2', '001_test', 'def apply(ctx): pass\ndef verify(ctx): return True\n')
        self.commit()
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            self.apply()
        self.assertIsNotNone(version.admission_reason(self.root, self.runtime))

    def test_uninitialized_baseline_downgrade_and_missing_ledger(self):
        self.use_fresh_runtime()
        version.initialize(self.runtime)
        self.release('0.7.2')
        self.commit()
        self.assertEqual(self.apply(baseline='0.7.2')['status'], 'initialized')
        self.release('0.7.1')
        self.assertIn('older than data version', version.admission_reason(self.root, self.runtime) or '')
        version.ledger_path(self.runtime).unlink()
        self.assertIn('check failed', version.admission_reason(self.root, self.runtime) or '')
        with self.assertRaises(version.sqlite3.Error):
            version.initialize(self.runtime, required=True)

    def test_fresh_server_automatically_skips_historical_patches(self):
        self.use_fresh_runtime()
        self.release('0.7.2')
        self.write('results/README.md', 'Checkout template')
        (self.root / 'results/.DS_Store').touch()
        (self.root / 'data/Interim/empty').mkdir(parents=True)
        (self.root / 'models/nn').mkdir(parents=True)
        outbox = self.runtime.parent / 'email_outbox'
        outbox.mkdir()
        (outbox / '.lock').touch()
        self.patch_file('0.7.2', '001_historical', 'raise AssertionError("historical patch ran")\n')
        self.commit()

        preview = version.status(self.root, self.runtime, required=False)
        self.assertEqual(preview['pending'], [])
        self.assertIsNone(preview['baseline'])
        self.assertFalse(version.ledger_path(self.runtime).exists())
        version.initialize(self.runtime)
        self.assertIn('awaiting automatic initialization', version.admission_reason(self.root, self.runtime) or '')
        self.git_worker(self.control())
        worker = git_update._channel_update(self.root, {'enabled': False})
        self.assertEqual(worker, {'status': 'ready', 'version': '0.7.2', 'patches': []})
        state = version.status(self.root, self.runtime)
        self.assertEqual(state['baseline'], '0.7.2')
        self.assertEqual(state['records'], [])
        self.assertIsNone(version.admission_reason(self.root, self.runtime))

        self.release('0.7.3')
        self.patch_file('0.7.3', '001_next', 'def apply(ctx): pass\ndef verify(ctx): return True\n')
        self.commit()
        self.assertEqual(self.apply()['patches'], ['0.7.3/001'])

    def test_import_without_ledger_requires_explicit_data_version(self):
        self.use_fresh_runtime()
        self.release('0.7.2')
        data = self.write('models/nn/imported/metadata.json', '{}')
        self.patch_file('0.7.2', '001_upgrade', 'def apply(ctx): pass\ndef verify(ctx): return True\n')
        self.commit()
        with self.assertRaisesRegex(version.MigrationError, 'init --baseline'):
            version.status(self.root, self.runtime, required=False)
        self.assertFalse(version.ledger_path(self.runtime).exists())

        version.initialize(self.runtime)
        self.assertIn('init --baseline', version.admission_reason(self.root, self.runtime) or '')
        with self.assertRaisesRegex(version.MigrationError, 'init --baseline'):
            self.apply()
        with closing(version.connect(self.runtime, readonly=True)) as db:
            self.assertEqual(version.read_state(db), (None, None))
        self.assertTrue(data.exists())
        self.assertEqual(self.apply(baseline='0.7.1')['status'], 'initialized')
        self.assertEqual(self.apply()['patches'], ['0.7.2/001'])

    def test_imported_host_artifacts_also_block_baseline_inference(self):
        self.use_fresh_runtime()
        for relative in ('optuna/imported.sqlite', 'email_outbox/.archive/imported.eml'):
            path = self.runtime.parent / relative
            path.parent.mkdir(parents=True)
            path.touch()
            with self.assertRaisesRegex(version.MigrationError, 'init --baseline'):
                version.status(self.root, self.runtime, required=False)
            path.unlink()

    def test_rename_reuses_legacy_history_and_preserves_successful_patch_identity(self):
        self.release('0.7.2')
        path = self.patch_file('0.7.2', '001_test', 'def apply(ctx): pass\ndef verify(ctx): return True\n')
        self.commit()
        self.assertEqual(self.apply()['patches'], ['0.7.2/001'])
        legacy = self.runtime / 'version_autofix'
        recorded_path = 'scripts/.version_autofix/0.7.2/001_test.py'
        with closing(version.connect(self.runtime)) as db, db:
            db.execute('UPDATE attempts SET path=?', (recorded_path,))
        version.ledger_path(self.runtime).parent.rename(legacy)
        self.write('models/imported/metadata.json', '{}')

        self.assertTrue(version.activation({'version_autofix': True}))
        version.initialize(self.runtime, required=True)
        self.assertIsNone(version.admission_reason(self.root, self.runtime))
        self.assertEqual(self.apply()['patches'], [])
        self.assertEqual(version.status(self.root, self.runtime)['records'][0]['path'], recorded_path)
        self.assertFalse((self.runtime / 'version_patch').exists())
        path.write_text('def verify(ctx): return True\n')
        self.assertIn('Successful patch changed', version.admission_reason(self.root, self.runtime) or '')

        (self.runtime / 'version_patch').mkdir()
        with self.assertRaisesRegex(version.MigrationError, 'Both version patch state directories'):
            version.initialize(self.runtime, required=True)

    def test_v080_preserves_an_unfinished_retired_patch(self):
        self.release('0.7.33')
        old = self.patch_file('0.7.33', '001_old', 'def apply(ctx): pass\ndef verify(ctx): return False\n')
        self.commit()
        self.assertEqual(self.apply()['status'], 'blocked')
        with closing(version.connect(self.runtime)) as db:
            before = [dict(row) for row in db.execute('SELECT * FROM attempts')]
        old.unlink()
        self.release('0.8.0')
        self.commit()
        with self.assertRaisesRegex(version.MigrationError, 'Unfinished patch changed identity'):
            version.status(self.root, self.runtime)
        with closing(version.connect(self.runtime)) as db:
            self.assertEqual([dict(row) for row in db.execute('SELECT * FROM attempts')], before)

    def test_v080_retains_legacy_attempts_and_checks_new_patch_integrity(self):
        body = 'def apply(ctx): pass\ndef verify(ctx): return True\n'
        self.release('0.7.33')
        old = self.patch_file('0.7.33', '001_old', body)
        self.commit()
        self.assertEqual(self.apply()['patches'], ['0.7.33/001'])
        before = version.status(self.root, self.runtime)['records']
        old.unlink()

        self.release('0.8.0')
        self.commit()
        head = self.git('rev-parse', 'HEAD').decode().strip()
        preview = version.preview_pending(self.root, self.runtime, head, '0.8.0')
        self.assertEqual(preview['records'], before)
        self.assertEqual(preview['pending'], [])
        self.assertEqual(self.apply()['patches'], [])
        self.assertEqual(version.status(self.root, self.runtime)['records'], before)

        self.release('0.8.1')
        patch_file = self.patch_file('0.8.1', '001_new', body)
        self.commit()
        self.assertEqual(self.apply()['patches'], ['0.8.1/001'])
        for action in ('change', 'delete'):
            with self.subTest(action=action):
                if action == 'change':
                    patch_file.write_text(body + '# changed')
                else:
                    patch_file.unlink()
                self.commit()
                with self.assertRaisesRegex(version.MigrationError, 'changed or disappeared: 0.8.1/001'):
                    version.status(self.root, self.runtime)
                with self.assertRaisesRegex(version.MigrationError, 'changed or disappeared: 0.8.1/001'):
                    version.preview_pending(self.root, self.runtime, self.git('rev-parse', 'HEAD').decode().strip(), '0.8.1')

    def test_manual_upgrade_runs_when_fetch_disabled_and_defers_on_code_lock(self):
        self.git_worker(self.control())
        self.release('0.7.2')
        self.commit()
        with version.code_lease(self.scheduling):
            self.assertEqual(git_update._channel_update(self.root, {'enabled': False})['status'], 'deferred')
        self.assertEqual(git_update._channel_update(self.root, {'enabled': False})['status'], 'ready')
        self.assertEqual(git_update._channel_update(self.root, {'enabled': False})['status'], 'disabled')

    def test_worklist_keeps_queue_until_patch_retry_verifies(self):
        from src.proj.util.script.script_lock import ScriptLock

        self.release('0.7.2')
        self.patch_file('0.7.2', '001_wait', """
import time

def apply(ctx):
    (ctx.root.parent / 'started').touch()
    deadline = time.monotonic() + 15
    while not (ctx.root.parent / 'finish').exists():
        if time.monotonic() > deadline:
            raise TimeoutError('test did not release patch')
        time.sleep(.02)

def verify(ctx):
    return (ctx.root.parent / 'valid').exists()
""")
        self.commit()
        store = RunStore(self.scheduling / 'runs.sqlite')
        request = dict(id='queued-model', task='model', version='model-v1', owner=idle_queue.OWNER, phase='queued')
        store.put(request)
        self.enterContext(patch.object(idle_queue, 'runtime_dir', return_value=self.scheduling))
        self.enterContext(patch.object(idle, 'runtime_dir', return_value=self.scheduling))
        self.enterContext(patch.object(patch_admission, 'business_lease', partial(patch_admission.business_lease, root=self.root)))
        self.enterContext(patch.object(idle, 'RunStore', return_value=store))
        self.enterContext(patch.object(ScriptLock, 'LOCK_DIR', self.scheduling / 'script_lock'))
        self.enterContext(patch.object(idle_queue, 'installed_config', return_value={'watchdog': {'jobs': {
            'idle_worklist': {'enabled': True}}}}))
        self.enterContext(patch.object(idle, 'idle_reason', return_value=None))
        self.enterContext(patch.object(idle, 'candidate', return_value=request))
        self.enterContext(patch('src.ops.scheduling.maintenance_gate.permit', return_value=nullcontext()))
        launch = self.enterContext(patch.object(idle, '_launch', return_value=0))

        def assert_waiting(reason):
            self.assertIn(reason, idle.dispatch({'enabled': True}, store)['idle_worklist'])
            self.assertEqual(idle.worker(), 0)
            self.assertEqual(store.owned(idle_queue.OWNER), [request])
            launch.assert_not_called()

        self.assertEqual(idle.worker(), 0)
        launch.assert_called_once()
        launch.reset_mock()
        store.put(dict(request, phase='queued'))
        with ThreadPoolExecutor(max_workers=1) as pool:
            attempt = pool.submit(self.apply)
            try:
                deadline = time.monotonic() + 10
                while not (self.root.parent / 'started').exists():
                    self.assertLess(time.monotonic(), deadline, 'patch child did not start')
                    self.assertFalse(attempt.done())
                    time.sleep(.02)
                assert_waiting('Code lease occupied')
            finally:
                (self.root.parent / 'finish').touch()
            self.assertEqual(attempt.result(timeout=10)['status'], 'blocked')
        assert_waiting('retry 0.7.2/001')
        (self.root.parent / 'valid').touch()
        self.assertEqual(self.apply(retry='0.7.2/001')['status'], 'ready')
        self.assertEqual(idle.worker(), 0)
        launch.assert_called_once()
        self.assertEqual(launch.call_args.args[0]['id'], request['id'])

    def test_worklist_waits_for_first_ledger_on_legacy_install(self):
        self.use_fresh_runtime()
        with (patch.object(idle_queue, 'runtime_dir', return_value=self.scheduling),
              patch.object(idle, 'runtime_dir', return_value=self.scheduling),
              patch.object(idle_queue, 'installed_config', return_value={'scheduler_version': 3}),
              patch.object(idle, 'RunStore') as store):
            self.assertIn('migration check failed', idle.dispatch({'enabled': True})['idle_worklist'])
            self.assertEqual(idle.worker(), 0)
            store.assert_not_called()
        self.assertFalse(version.ledger_path(self.runtime).exists())

    def test_daily_runs_while_pending_and_workers_wait_during_patch_and_after_failure(self):
        controls = self.control()
        runs = RunStore(self.scheduling / 'runs.sqlite')
        tasks = {'daily_update': 'data', 'weekly_update': 'data', 'rcquant_sec_backfill': 'independent'}
        config = {'timezone': 'UTC', 'tasks': {name: {'enabled': True, 'lock_group': name, 'channel': group}
                                              for name, group in tasks.items()}}
        self.enterContext(patch.object(patch_admission, 'business_lease', partial(patch_admission.business_lease, root=self.root)))
        for module in (calendar_lanes, autofix, runner):
            self.enterContext(patch.object(module, 'runtime_dir', return_value=self.scheduling))
        for module in (calendar_lanes, autofix):
            self.enterContext(patch.object(module, 'state_dir', return_value=controls.directory))
        self.enterContext(patch.object(calendar_lanes, 'require_installed_config', return_value=config))
        self.enterContext(patch.object(calendar_lanes, 'RunStore', return_value=runs))
        self.enterContext(patch.object(channels, 'enabled', return_value=True))
        self.enterContext(patch('src.ops.scheduling.maintenance_gate.configured', return_value=True))
        self.enterContext(patch('src.ops.scheduling.maintenance_gate.permit', return_value=nullcontext()))
        self.enterContext(patch('src.ops.scheduling.process_scope.process_cgroup', return_value='/learndl-autofix.service'))
        self.enterContext(patch.object(runner, 'installed_config', return_value=None))
        launch = self.enterContext(patch.object(runner, '_run', return_value=runner.CalendarExit(0)))
        controls.register([{'id': 'test-repair', 'script': 'scripts/test.py'}], 'fixture')
        self.enterContext(patch.object(autofix, 'discover', return_value=True))
        repair = self.enterContext(patch.object(autofix, 'execute',
                                  side_effect=lambda store, root, row: store.update(row['id'], phase='success')))
        legacy_script = self.enterContext(patch.object(runner.subprocess, 'call', return_value=0))

        self.release('0.7.2')
        self.patch_file('0.7.2', '001_check', "def apply(ctx): pass\ndef verify(ctx): return (ctx.root.parent / 'valid').exists()")
        self.commit()
        with version.code_lease(self.scheduling), patch.dict(os.environ, {'LEARNDL_SCHEDULE_SLOT': '123'}):
            for task in tasks:
                runner.run(task)
        queued = controls.scheduled()
        self.assertEqual(len(queued), 3)

        def try_workers():
            for task in tasks:
                self.assertEqual(calendar_lanes.worker(task), 0)
            with patch.object(sys, 'platform', 'linux'):
                self.assertEqual(autofix.worker(), 0)

        def assert_waiting():
            try_workers()
            runner.run_deferred(controls)
            self.assertEqual(runner.legacy('daily_update', []), 75)
            self.assertEqual(controls.scheduled(), queued)
            launch.assert_not_called()
            repair.assert_not_called()
            legacy_script.assert_not_called()

        self.assertEqual(calendar_lanes.worker('daily_update'), 0)
        self.assertEqual(launch.call_args.args[0], 'daily_update')
        self.assertEqual(runner.legacy('daily_update', []), 0)
        launch.reset_mock()
        legacy_script.reset_mock()
        with patch.dict(os.environ, {'LEARNDL_SCHEDULE_SLOT': '124'}):
            runner.run('daily_update')
        queued = controls.scheduled()
        self.assertEqual(len(queued), 3)
        with version.code_lease(self.scheduling):
            assert_waiting()
        self.assertEqual(self.apply()['status'], 'blocked')
        assert_waiting()
        (self.root.parent / 'valid').touch()
        self.assertEqual(self.apply(retry='0.7.2/001')['status'], 'ready')
        try_workers()
        self.assertEqual([call.args[0] for call in launch.call_args_list], list(tasks))
        self.assertEqual(controls.scheduled(), [])
        repair.assert_called_once()
        self.assertEqual(runner.legacy('daily_update', []), 0)
        legacy_script.assert_called_once()

    def test_calendar_script_holds_patch_lock_across_exec_after_runner_exits(self):
        from src.proj.util.script.script_lock import ScriptLockMultiple

        script = self.write('fixture.py', """
from pathlib import Path
import sys

Path(__file__).with_suffix('.ready').touch()
sys.stdin.buffer.read()
""")
        config = {'tasks': {'daily_update': {'enabled': True, 'entrypoint': 'daily_update', 'args': [],
                                             'lock_group': 'daily_update', 'overlap': 'skip', 'timeout_seconds': 60}}}
        store = RunStore(self.scheduling / 'runs.sqlite')
        self.enterContext(patch.object(runner, 'RunStore', return_value=store))
        self.enterContext(patch.object(runner, 'resolve_entrypoint', return_value=script))
        self.enterContext(patch.object(ScriptLockMultiple, 'LOCK_DIR', self.scheduling / 'script-locks'))
        popen = subprocess.Popen
        children = []

        def start_child(command, **kwargs):
            # Launch attribution also runs Git. Simulate a runner exit only
            # for the calendar worker, leaving the Git probes untouched.
            if command[0] == 'git':
                return popen(command, **kwargs)
            child = popen(command, **kwargs, stdin=subprocess.PIPE)
            children.append(child)
            return Mock(pid=child.pid, wait=Mock(side_effect=SystemExit))

        try:
            with (self.assertRaises(SystemExit),
                  version.business_lease(self.scheduling, root=self.root) as fd,
                  patch.object(runner.subprocess, 'Popen', side_effect=start_child)):
                runner._run('daily_update', code_fd=fd, config_snapshot=config)
            child, = children
            deadline = time.monotonic() + 10
            while not script.with_suffix('.ready').exists():
                self.assertIsNone(child.poll())
                self.assertLess(time.monotonic(), deadline, 'calendar script did not start')
                time.sleep(.02)
            with self.assertRaises(version.CodeBusy), version.code_lease(self.scheduling):
                self.fail('Patch entered while calendar script was alive')
        finally:
            for child in children:
                child.communicate(timeout=10)
        with version.code_lease(self.scheduling):
            self.assertEqual(children[0].returncode, 0)

    def test_upstream_plan_is_visible_while_local_patch_waits_for_live_reader(self):
        from src.ops.scheduling import remote_upgrade

        self.git_worker(self.control())
        self.release('0.7.2')
        self.patch_file('0.7.2', '001_applied', 'def apply(ctx): pass\ndef verify(ctx): return True\n')
        self.commit()
        self.apply()
        self.release('0.7.3')
        self.patch_file('0.7.3', '001_local', 'def apply(ctx): pass\ndef verify(ctx): return True\n')
        self.commit()
        before = self.git('rev-parse', 'HEAD')

        origin = self.root.parent / 'origin'
        self.git('clone', str(self.root), str(origin))
        self.git('remote', 'add', 'origin', str(origin))
        (origin / version.VERSION_FILE).write_text("__version__ = '0.7.4'\n")
        patch_file = origin / version.PATCH_DIRECTORY / '0.7.4' / '001_remote.py'
        patch_file.parent.mkdir()
        patch_file.write_text('def apply(ctx): pass\ndef verify(ctx): return True\n')
        self.git('-C', str(origin), 'add', '.')
        self.git('-C', str(origin), '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                 'commit', '-m', 'Remote upgrade')
        remote = self.git('-C', str(origin), 'rev-parse', 'HEAD').decode().strip()

        with version.code_lease(self.scheduling, shared=True):
            self.assertEqual(git_update._channel_update(self.root, {'enabled': True})['status'], 'deferred')
            sample = remote_upgrade.read(self.scheduling)
            assert sample is not None
            self.assertEqual((sample.get('version'), sample.get('revision'), sample.get('applied')), ('0.7.4', remote, '0.7.2'))
            self.assertIsNotNone(sample.get('sampled_at'))
            self.assertEqual([row['id'] for row in sample.get('pending_patches', [])], ['0.7.3/001', '0.7.4/001'])
            self.assertEqual(self.git('rev-parse', 'HEAD'), before)
            self.assertFalse((self.root / '.git/FETCH_HEAD').exists())
            self.assertEqual(version.status(self.root, self.runtime)['applied'], '0.7.2')
            self.assertFalse((self.scheduling / 'training-git-request.json').exists())
            self.assertTrue((self.scheduling / 'training-patch-request.json').is_file())
            origin.rename(origin.with_name('offline-origin'))
            self.assertEqual(git_update._channel_update(self.root, {'enabled': True})['status'], 'deferred')
        stale = remote_upgrade.read(self.scheduling)
        assert stale is not None
        self.assertEqual((stale['status'], stale.get('sampled_at'), stale.get('pending_patches')),
                         ('stale', sample.get('sampled_at'), sample.get('pending_patches', [])))

    def test_upstream_version_survives_unreadable_patch_ledger(self):
        from src.ops.scheduling import remote_upgrade

        revision = self.git('rev-parse', 'HEAD').decode().strip()
        with patch('src.ops.patch_ledger.connect', side_effect=version.sqlite3.OperationalError('database busy')):
            remote_upgrade.record(self.root, self.scheduling, revision, "__version__ = '0.7.1'")
        sample = remote_upgrade.read(self.scheduling)
        assert sample is not None
        self.assertEqual((sample['status'], sample.get('version'), sample.get('revision')), ('current', '0.7.1', revision))
        self.assertNotIn('pending_patches', sample)

    def test_malformed_committed_timeout_leaves_upstream_list_unconfirmed(self):
        from src.ops.scheduling import remote_upgrade

        self.release('0.7.2')
        self.patch_file('0.7.2', '001_patch', 'def apply(ctx): pass\ndef verify(ctx): return True\n')
        self.write(f'{version.PATCH_DIRECTORY}/0.7.2/timeouts.json', '{"unknown.py": 5}')
        self.commit()
        revision = self.git('rev-parse', 'HEAD').decode().strip()
        remote_upgrade.record(self.root, self.scheduling, revision, "__version__ = '0.7.2'")
        sample = remote_upgrade.read(self.scheduling)
        assert sample is not None
        self.assertEqual(sample.get('version'), '0.7.2')
        self.assertNotIn('pending_patches', sample)

    def test_auto_update_defers_patch_to_checkout_verification(self):
        self.apply()
        store = self.control()
        self.git_worker(store)
        origin = self.root.parent / 'origin'
        self.git('clone', str(self.root), str(origin))
        self.git('remote', 'add', 'origin', str(origin))
        (origin / version.VERSION_FILE).write_text("__version__ = '0.7.2'\n")
        location = origin / version.PATCH_DIRECTORY / '0.7.2' / '001_patch.py'
        location.parent.mkdir(parents=True)
        location.write_text('def apply(ctx): pass\ndef verify(ctx): return True\n')
        self.git('-C', str(origin), 'add', '.')
        self.git('-C', str(origin), '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-m', 'upgrade')
        with patch.object(upgrade_notifications, 'queue_update_email', return_value='notice'):
            result = git_update._channel_update(self.root, {'enabled': True})
        self.assertEqual(result['status'], 'updated')
        self.assertTrue(result['checkout_attempted'])
        self.assertEqual(priority.read(store)['phase'], 'checkout')
        self.assertEqual(version.status(self.root, self.runtime)['records'], [])
        self.assertEqual(git_update._channel_update(self.root, {'enabled': True})['status'], 'verified')
        self.assertIsNone(version.admission_reason(self.root, self.runtime))
        self.assertEqual(priority.read(store)['phase'], 'idle')

    def test_local_verification_releases_worker_lock_between_retries_and_never_fetches(self):
        self.apply()
        store = self.control()
        self.git_worker(store)
        head = self.git('rev-parse', 'HEAD').decode().strip()
        priority.write(store, dict(priority.read(store), phase='checkout', target=head))
        lease = portalocker.Lock(self.scheduling / 'git_update.lock', timeout=0)
        lease.acquire()
        self.addCleanup(lease.release)

        def unlock(*_args, **_kwargs):
            with portalocker.Lock(self.scheduling / 'git-worker.lock', timeout=0):
                lease.release()

        from src.proj import PATH
        with (patch.object(PATH, 'main', self.root),
              patch('src.ops.scheduling.checkout.run_git', wraps=checkout.run_git) as git,
              patch.object(git_update.logger, 'warning', side_effect=unlock) as log):
            self.assertEqual(git_update._verify_local_checkout({})['status'], 'verified')
            self.assertEqual(git_update._verify_local_checkout({})['status'], 'skipped')
        log.assert_called_once()
        self.assertIn('git_update.lock', str(log.call_args_list))
        self.assertFalse(any('fetch' in call.args[1] for call in git.call_args_list))
        self.assertEqual(priority.read(store)['verified_head'], head)

    def test_local_verification_exhausts_retry_budget_without_clearing_pending(self):
        store = self.control()
        self.git_worker(store)
        priority.write(store, dict(priority.read(store), phase='checkout', target='pending'))
        with (portalocker.Lock(self.scheduling / 'git-worker.lock', timeout=0),
              patch.object(git_update.time, 'sleep') as sleep):
            result = git_update._verify_local_checkout({}, retry_seconds=0)
        sleep.assert_not_called()
        self.assertEqual(result['status'], 'deferred')
        self.assertIn('git-worker.lock', result['reason'])
        self.assertEqual(priority.read(store)['phase'], 'checkout')

    def test_verified_checkout_releases_daily_lane_when_patch_is_deferred(self):
        store = self.control()
        self.git_worker(store)
        self.release('0.7.2')
        self.patch_file('0.7.2', '001_check', 'def apply(ctx): pass\ndef verify(ctx): return True\n')
        self.commit()
        head = self.git('rev-parse', 'HEAD').decode().strip()
        channels.reserve(store, 'git', channels.GROUPS)
        channels.running(store, 'git')
        priority.write(store, {'phase': 'checkout', 'last_completed': 0, 'target': head})
        with patch('src.ops.scheduling.maintenance_activity.training_blocker', return_value='training active'):
            self.assertEqual(git_update._channel_update(self.root, {})['status'], 'deferred')
        self.assertEqual(priority.read(store)['verified_head'], head)
        self.assertIsNone(channels.blocker(store, 'data'))
        self.assertTrue(version.needs_migration(self.root, self.runtime))
        with version.business_lease(self.scheduling, root=self.root):
            self.assertEqual(git_update._channel_update(self.root, {})['status'], 'deferred')
            self.assertIn('"id": "0.7.2"', (self.scheduling / 'training-patch-request.json').read_text())
        self.assertEqual(git_update._channel_update(self.root, {})['patches'], ['0.7.2/001'])
        self.assertFalse((self.scheduling / 'training-patch-request.json').exists())

    def test_blocked_worker_fetches_and_retries_once_per_new_commit(self):
        store = self.control()
        self.git_worker(store)
        origin = self.root.parent / 'origin'
        self.git('clone', str(self.root), str(origin))
        self.git('remote', 'add', 'origin', str(origin))
        (origin / version.VERSION_FILE).write_text("__version__ = '0.7.2'\n")
        location = origin / version.PATCH_DIRECTORY / '0.7.2' / '001_patch.py'
        location.parent.mkdir(parents=True)
        location.write_text('def apply(ctx): pass\ndef verify(ctx): return False\n')

        def publish(message):
            self.git('-C', str(origin), 'add', '.')
            self.git('-C', str(origin), '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-m', message)

        def worker(expected):
            result = git_update._channel_update(self.root, {'enabled': True})
            self.assertEqual(result['status'], expected, result)
            return version.status(self.root, self.runtime)['records']

        with patch.object(upgrade_notifications, 'queue_update_email', return_value='notice'):
            publish('broken release')
            self.assertEqual(worker('updated'), [])
            attempts = worker('blocked')
            self.assertEqual(len(attempts), 1)
            self.assertEqual(worker('blocked'), attempts)
            self.assertEqual(priority.read(store)['phase'], 'blocked')

            (origin / 'fix-notes.txt').write_text('new revision, still broken')
            publish('first fix')
            result = git_update._channel_update(
                self.root, {'enabled': True, 'retry_failed_patch_on_update': False})
            self.assertEqual(result['status'], 'blocked')
            self.assertEqual(version.status(self.root, self.runtime)['records'], attempts)

            self.assertEqual(worker('updated'), attempts)
            attempts = worker('blocked')
            self.assertEqual([row['status'] for row in attempts], ['failed', 'failed'])
            self.assertNotEqual(attempts[0]['commit_hash'], attempts[1]['commit_hash'])
            self.assertEqual(worker('blocked'), attempts)

            location.write_text('def apply(ctx): pass\ndef verify(ctx): return True\n')
            publish('working fix')
            before = self.git('rev-parse', 'HEAD')
            with version.code_lease(self.scheduling, shared=True):
                deferred = git_update._channel_update(self.root, {'enabled': True})
                self.assertEqual(deferred['status'], 'deferred')
                self.assertEqual(deferred['repair_head'],
                                 self.git('rev-parse', 'refs/learndl/watchdog-master').decode().strip())
                self.assertEqual(self.git('rev-parse', 'HEAD'), before)
            self.assertEqual(worker('updated'), attempts)
            attempts = worker('verified')
            self.assertEqual([row['status'] for row in attempts], ['failed', 'failed', 'success'])
        self.assertEqual(priority.read(store)['phase'], 'idle')
        self.assertTrue(version.status(self.root, self.runtime)['ready'])

    def test_manual_fast_forward_recovers_on_watchdog_tick(self):
        store = self.control()
        self.git_worker(store)
        self.release('0.7.2')
        path = self.patch_file('0.7.2', '001_patch', 'def apply(ctx): pass\ndef verify(ctx): return False\n')
        self.commit()
        original = self.git('rev-parse', 'HEAD').decode().strip()
        priority.write(store, {'phase': 'checkout', 'last_completed': 0, 'target': original})
        self.assertEqual(git_update._channel_update(self.root, {})['status'], 'blocked')

        origin = self.root.parent / 'origin'
        self.git('clone', str(self.root), str(origin))
        self.git('remote', 'add', 'origin', str(origin))
        target = path.relative_to(self.root)
        (origin / target).write_text('def apply(ctx): pass\ndef verify(ctx): return True\n')
        self.git('-C', str(origin), 'add', str(target))
        self.git('-C', str(origin), '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-m', 'fix')
        self.git('pull', '--ff-only', 'origin', 'master')
        # A fresh worker verifies the new checkout against the failed attempt.
        result = git_update._channel_update(self.root, {'enabled': True})
        self.assertEqual(result['status'], 'verified', result)
        snapshot = version.status(self.root, self.runtime)
        self.assertEqual([row['status'] for row in snapshot['records']], ['failed', 'success'])
        self.assertTrue(snapshot['ready'])

    def test_bootstrap_admits_pending_but_holds_failed_patch_before_import(self):
        control = self.control().directory
        (control / 'worker-settings.json').write_text(json.dumps({'root': str(self.root), 'runtime': str(self.scheduling)}))
        (self.scheduling / 'installed.json').write_text('{"scheduler_version": 3, "version_patch": true}')
        self.release('0.7.2')
        self.patch_file('0.7.2', '001_check', 'def apply(ctx): pass\ndef verify(ctx): return False\n')
        self.commit()
        self.addCleanup(os.chdir, Path.cwd())
        with (patch.object(worker_bootstrap, '__file__', str(control / 'worker_bootstrap.py')),
              patch.object(sys, 'argv', ['bootstrap', 'lane', 'daily_update']),
              patch.object(sys, 'path', sys.path.copy()),
              patch.object(worker_bootstrap.runpy, 'run_module') as load):
            worker_bootstrap.main()
            load.assert_called_once_with('src.ops.scheduling.runner', run_name='__main__')
            load.reset_mock()
            self.assertEqual(self.apply()['status'], 'blocked')
            sys.argv = ['bootstrap', 'lane', 'daily_update']
            worker_bootstrap.main()
            load.assert_not_called()
            with patch.object(sys, 'argv', ['bootstrap', 'watchdog']):
                with version.code_lease(self.scheduling):
                    worker_bootstrap.main()
                    load.assert_not_called()
                worker_bootstrap.main()
                load.assert_called_once_with('src.ops.watchdog', run_name='__main__')
                load.reset_mock()

    def test_verified_git_checkout_stays_blocked_on_failure_but_allows_mail(self):
        store = self.control()
        control = store.directory
        head = self.git('rev-parse', 'HEAD').decode().strip()
        priority.write(store, {'phase': 'checkout', 'last_completed': 0, 'target': head})
        (control / 'worker-settings.json').write_text(json.dumps({'runtime': str(self.scheduling)}))
        (self.scheduling / 'installed.json').write_text('{"scheduler_version": 3}')
        with (patch.object(priority, 'enabled', return_value=True),
              patch('src.ops.scheduling.autofix_store.state_dir', return_value=control),
              patch.object(checkout, 'repository_blocker', return_value=None)):
            result = git_update._admitted_update(self.root, {}, migrate=lambda: {'status': 'blocked', 'reason': 'test'})
            self.assertEqual(result['status'], 'blocked')
            self.assertTrue(worker_bootstrap.wait_for_code(control, 'lane'))
            self.assertFalse(worker_bootstrap.wait_for_code(control, 'watchdog'))
            self.assertFalse(worker_bootstrap.wait_for_code(control, 'email_outbox'))
            result = git_update._admitted_update(self.root, {}, migrate=lambda: {'status': 'ready'})
            self.assertEqual(result['status'], 'verified')
            self.assertFalse(worker_bootstrap.wait_for_code(control, 'lane'))

    def test_failure_mail_is_deduplicated_and_retried(self):
        row = version.AttemptRecord(id='attempt', patch='0.7.2/001', commit_hash='abc', host='test',
                                    attempt=1, status='failed', log_path='/tmp/patch.log',
                                    started=1, finished=2, error='verification failed', path='patch.py', digest='test')
        sender = Mock(side_effect=[False, True])
        with patch.object(upgrade_mail_store, 'runtime_dir', return_value=self.scheduling):
            upgrade_notifications.queue_version_failure(row)
            upgrade_notifications.queue_version_failure(row)
            self.assertFalse(upgrade_notifications.deliver_update_emails(sender))
            self.assertTrue(upgrade_notifications.deliver_update_emails(sender))
            self.assertTrue(upgrade_notifications.deliver_update_emails(sender))
        self.assertEqual(sender.call_count, 2)
        self.assertIn('retry 0.7.2/001', sender.call_args.args[1])

    def test_ready_interface_recovery_defers_without_poisoning_next_patch(self):
        from src.ops.patch_services import PatchServices

        self.release('0.7.2')
        self.patch_file('0.7.2', '001_apply', 'def apply(ctx): pass\ndef verify(ctx): return True\n')
        self.commit()
        services = PatchServices(self.root, self.runtime)
        services.journal.parent.mkdir(parents=True, exist_ok=True)
        services.journal.write_text('{}')
        services.state_data = {'phase': 'ready', 'services': {}, 'experiments': [], 'restored': [], 'mappings': {}}
        # The temporary checkout contains the patch and version file only.
        # Let the real child process import the runner from the tested checkout.
        with (patch.dict(os.environ, PYTHONPATH=str(version.ROOT)),
              patch.object(version, 'ROOT', self.root),
              patch('src.ops.patch_services.PatchServices', return_value=services),
              patch.object(services, 'collect_paths'),
              patch.object(services, 'restore', return_value={'errors': {'cli': 'recovering'}}) as restore):
            self.assertTrue(services.reconcile_needed())
            first = self.apply()
            self.assertEqual(first['status'], 'deferred')
            self.notify.assert_not_called()
            state = version.status(self.root, self.runtime)
            self.assertIsNone(state['failed'])
            self.assertEqual(state['records'], [])
            self.assertEqual(services.state_data['phase'], 'ready')

            restore.side_effect = OSError('temporary startup error')
            self.assertEqual(self.apply()['status'], 'deferred')
            self.assertIsNone(version.status(self.root, self.runtime)['failed'])

            def recovered(*, ready):
                self.assertTrue(ready)
                services.journal.unlink()
                return {}

            restore.side_effect = recovered
            result = self.apply()
            self.assertEqual(result['status'], 'ready')
            state = version.status(self.root, self.runtime)
            self.assertIsNone(state['failed'])
            self.assertEqual(len(state['records']), 1)
            self.assertEqual(state['records'][0]['attempt'], 1)

    def test_interfaces_stay_available_during_patch_failure_and_retry(self):
        from src.ops.monitor_lock import interface_operation
        from src.ops.patch_services import PatchServices

        self.release('0.7.2')
        self.patch_file('0.7.2', '001_apply', 'def apply(ctx): pass\ndef verify(ctx): return True\n')
        self.commit()
        services = PatchServices(self.root, self.runtime)
        attempts = []

        def run(*args):
            with interface_operation(services.state, key='experiments'):
                self.assertFalse(services.journal.exists())
            attempts.append(True)
            if len(attempts) == 1:
                raise RuntimeError('temporary patch failure')

        with patch.object(version, 'ROOT', self.root), patch.object(version, 'run_patch', side_effect=run):
            self.assertEqual(self.apply()['status'], 'blocked')
            self.assertFalse(services.journal.exists())
            self.assertEqual(self.apply(retry='0.7.2/001')['status'], 'ready')
            self.assertFalse(services.journal.exists())

    def test_retry_can_adopt_corrected_commit_after_timer_sees_head_change(self):
        store = self.control()
        self.git_worker(store)
        self.release('0.7.2')
        script = 'def apply(ctx): pass\ndef verify(ctx): return %s\n'
        file = self.patch_file('0.7.2', '001_apply', script % 'False')
        self.commit()
        original = self.git('rev-parse', 'HEAD').decode().strip()
        priority.write(store, {'phase': 'checkout', 'last_completed': 0, 'target': original})
        self.assertEqual(git_update._channel_update(self.root, {})['status'], 'blocked')
        self.assertEqual(priority.read(store)['version_verified_head'], original)

        file.write_text(script % 'True')
        self.commit()
        self.assertEqual(git_update._channel_update(self.root, {})['status'], 'blocked')
        self.assertFalse(priority.read(store)['version_verified'])
        with version.code_lease(self.scheduling) as fd:
            with self.assertRaisesRegex(version.MigrationError, 'first failed'):
                version.verify_manual_checkout(self.root, self.runtime, retry='0.7.2/002')
            self.assertEqual(priority.read(store)['target'], original)
            version.verify_manual_checkout(self.root, self.runtime, retry='0.7.2/001')
            version.apply_pending(self.root, self.runtime, pass_fds=(fd,), notify=self.notify, retry='0.7.2/001')
        self.assertEqual(git_update._channel_update(self.root, {})['status'], 'verified')
