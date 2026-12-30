"""Real file-lock admission, expiry, independent workers and version-3 policy."""
from __future__ import annotations

__all__ = [
    'ChannelsTest',
]
import os
import json
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
from threading import Barrier
import time
import unittest
from unittest.mock import ANY, patch
from datetime import datetime
from zoneinfo import ZoneInfo

import portalocker

from src.ops.scheduling import channels, calendar_lanes, priority, maintenance_gate, runner
from src.ops.scheduling.autofix_store import initialize, Store
from src.ops.scheduling.run_store import RunStore


class ChannelsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.root = self.base/'project'
        self.root.mkdir()
        self.control = self.base/'control'
        initialize(self.control, self.root)
        self.store = Store(self.control)
        priority.initialize(self.store)
        channels.initialize(self.store)
        self.config = {'scheduler_version': 3, 'timezone': 'Asia/Shanghai', 'tasks': {
            name: {'channel': channel, 'lock_group': name, 'enabled': True,
                   'window': 'rcquant_evening' if channel == 'independent' else None}
            for name, channel in [('daily_update', 'data'), ('weekly_update', 'data'),
                                  ('rcquant_sec_backfill', 'independent')]},
            'watchdog': {'jobs': {'git_auto_update': {'enabled': True, 'interval_seconds': 60}}}}
        for module in (channels, priority):
            self.enterContext(patch.object(module, 'installed_config', return_value=self.config))
        self.enterContext(patch.object(calendar_lanes, 'require_installed_config', return_value=self.config))
        self.enterContext(patch('src.ops.scheduling.install_request.current', return_value={}))
        self.enterContext(patch('src.ops.scheduling.install_request.reconcile', return_value={}))
        self.enterContext(patch('src.ops.scheduling.watchdog_notices.control_error'))
        self.enterContext(patch.object(calendar_lanes, 'state_dir', return_value=self.control))
        self.runs = RunStore(self.base/'runs.sqlite')
        self.enterContext(patch.object(calendar_lanes, 'RunStore', return_value=self.runs))

    def permit(self, kind):
        return maintenance_gate.permit(task_class=kind, directory=self.control, blocking=False)

    def test_deferred_queue_records_process_outcome_and_retries_only_when_requested(self):
        task = 'daily_update'
        outcomes = (
            (1, 'error', 'failed'), (19, '', 'failed'), (0, 'skipped', 'skipped'),
            (75, 'killed', 'killed'), (75, 'paused', 'queued'), (0, 'complete', 'finished'),
        )
        with (patch.object(maintenance_gate, 'permit', return_value=nullcontext()),
              patch.object(runner.patch_admission, 'business_lease', return_value=nullcontext(0)),
              patch.object(runner, '_run') as launch):
            for slot, (code, status, expected) in enumerate(outcomes):
                with self.subTest(code=code, status=status):
                    key = f'{task}:{slot}'
                    self.store.enqueue(task, slot)
                    launch.return_value = runner.CalendarExit(code, status)
                    runner.run_deferred(self.store)
                    with self.store.connect() as db:
                        state, = db.execute('SELECT state FROM scheduled WHERE id=?', (key,)).fetchone()
                    self.assertEqual(state, expected)
                    if expected == 'queued':
                        launch.return_value = runner.CalendarExit(0)
                        runner.run_deferred(self.store)
                    self.assertEqual(self.store.scheduled(), [])
            self.assertEqual(launch.call_count, len(outcomes) + 1)

    def test_manual_checkout_wait_stays_outside_locks_and_rechecks_at_admission(self):
        prior = priority.read(self.store)
        pending = dict(prior, phase='checkout', target='pending')
        priority.write(self.store, pending)
        original = channels.checkout_blocker
        checks = []
        def inspect(store, kind, **kwargs):
            checks.append(priority.read(store)['phase'])
            if len(checks) == 3:
                # A new checkout appeared between the outside read and admission.
                priority.write(store, pending)
            return original(store, kind, **kwargs)

        waits = []
        def release(_delay):
            waits.append(len(checks))
            with (portalocker.Lock(self.control / 'admission.lock', timeout=0),
                  portalocker.Lock(self.control / 'gate.lock', timeout=0)):
                priority.write(self.store, prior)

        with (patch.object(channels, 'checkout_blocker', side_effect=inspect),
              patch.object(maintenance_gate.time, 'sleep', side_effect=release),
              patch.object(maintenance_gate, '_script_code_lease', return_value=nullcontext()) as lease,
              patch('src.ops.patch_admission.activation', return_value=False)):
            with maintenance_gate.permit(directory=self.control, code=True):
                self.assertEqual(waits, [1, 3])
        self.assertEqual(lease.call_count, 2)
        self.assertEqual(checks, ['checkout', 'idle', 'idle', 'idle', 'idle'])

    def test_named_lock_reason_when_git_cannot_enter(self):
        with portalocker.Lock(self.control / 'admission.lock', timeout=0):
            with self.assertRaisesRegex(maintenance_gate.MaintenanceLockBusy, 'exclusive lock busy: .*admission.lock, holder PID'):
                with maintenance_gate.permit(directory=self.control, blocking=False, exclusive=True, task_class='git'):
                    self.fail('git entered an occupied admission lock')

    def test_due_check_does_not_block_business(self):
        self.assertTrue(priority.git_due(self.store))
        for kind in ('data', 'research', 'independent', 'manual', 'autofix:fix'):
            with self.permit(kind):
                pass

    def test_blocking_scope_and_physical_existing_task(self):
        with channels.leases(self.store, 'research'):
            self.assertTrue(channels.reserve(self.store, 'autofix:fix', ['research', 'data']))
            for kind in ('data', 'research'):
                with self.permit(kind):
                    pass
            for kind in ('independent', 'manual', 'system'):
                with self.permit(kind):
                    pass
            with self.assertRaises(maintenance_gate.MaintenanceBusy):
                with self.permit('autofix:fix'):
                    pass
        with self.permit('autofix:fix'):
            channels.running(self.store, 'autofix:fix')
        channels.release(self.store, 'autofix:fix')
        with self.permit('data'):
            pass

    def test_wait_timeout_is_per_request_and_keeps_original_age(self):
        start = time.time()
        self.assertTrue(channels.reserve(self.store, 'autofix:first', ['research'], start))
        self.assertFalse(channels.reserve(self.store, 'autofix:first', ['research'], start + 3600))
        self.assertTrue(channels.reserve(self.store, 'git', channels.GROUPS, start + 3600))
        self.assertTrue(channels.reserve(self.store, 'autofix:second', ['data'], start + 3600))
        self.assertTrue(channels.reserve(self.store, 'autofix:first', ['research'], start + 4500))
        self.assertEqual(channels.request(self.store, 'autofix:first')['requested_at'], start)

    def test_ordinary_git_wait_is_invisible_to_older_continuous_workers(self):
        start = time.time()
        channels.reserve(self.store, 'git', channels.GROUPS, start)
        for version_upgrade in (False, True, False):
            with self.subTest(version_upgrade=version_upgrade):
                channels.reserve(self.store, 'git', channels.GROUPS, start + 1, version_upgrade=version_upgrade)
                request = channels.request(self.store, 'git')
                self.assertEqual(request['phase'], 'waiting')
                self.assertEqual(request['requested_at'], start)
                self.assertEqual(request['version_upgrade'], version_upgrade)
                with self.store.connect(readonly=True) as db:
                    legacy = db.execute('SELECT value FROM metadata WHERE key=?', (channels.KEY + ':git',)).fetchone()
                self.assertEqual(channels.read(self.store)['phase'], 'waiting' if version_upgrade else 'idle')
                self.assertEqual(json.loads(legacy[0]) if legacy else None, request if version_upgrade else None)

        channels.running(self.store, 'git')
        self.assertEqual(channels.read(self.store)['phase'], 'running')
        channels.release(self.store, 'git')
        self.assertEqual(channels.request(self.store, 'git'), {})
        self.assertEqual(channels.read(self.store)['phase'], 'idle')

    def test_git_retries_without_cooldown_and_notice_survives_reopening_store(self):
        start = time.time()
        with patch('src.ops.scheduling.watchdog_notices.control_error') as notice, \
                patch('src.ops.scheduling.maintenance_notice.capture', return_value={}):
            channels.reserve(self.store, 'git', channels.GROUPS, start)
            self.assertTrue(channels.reserve(self.store, 'git', channels.GROUPS, start + 3599))
            notice.assert_not_called()
            self.assertTrue(channels.reserve(self.store, 'git', channels.GROUPS, start + 3600))
            notice.assert_called_once()
            reopened = Store(self.control)
            self.assertNotIn('cooldown_until', channels.request(reopened, 'git'))
            self.assertTrue(channels.reserve(reopened, 'git', channels.GROUPS, start + 3660))
            self.assertTrue(channels.reserve(reopened, 'git', channels.GROUPS, start + 4500))
            # A later timeout, even on another day, must not generate another alert.
            self.assertTrue(channels.reserve(reopened, 'git', channels.GROUPS, start + 90000))
            notice.assert_called_once()
            self.assertEqual(channels.request(reopened, 'git')['requested_at'], start)
            # Completion/cancellation removes the request; a new request can alert.
            channels.release(reopened, 'git')
            channels.reserve(reopened, 'git', channels.GROUPS, start + 91000)
            channels.reserve(reopened, 'git', channels.GROUPS, start + 94600)
            self.assertEqual(notice.call_count, 2)

    def test_previously_notified_git_request_does_not_alert_again(self):
        start = time.time()
        channels.reserve(self.store, 'git', channels.GROUPS, start)
        state = channels.request(self.store, 'git')
        channels.save_request(self.store, dict(state, notified_at=start - 86400))
        with patch('src.ops.scheduling.watchdog_notices.control_error') as notice:
            self.assertTrue(channels.reserve(self.store, 'git', channels.GROUPS, start + 3600))
            notice.assert_not_called()

    def test_existing_git_cooldown_resumes_immediately(self):
        start = time.time()
        channels.reserve(self.store, 'git', channels.GROUPS, start)
        state = channels.request(self.store, 'git')
        channels.save_request(self.store, dict(state, phase='cooldown',
                             cooldown_until=start + 4500, notified_at=start + 3600))
        with patch('src.ops.scheduling.watchdog_notices.control_error') as notice:
            self.assertTrue(channels.reserve(self.store, 'git', channels.GROUPS, start + 3601))
            notice.assert_not_called()
        updated = channels.request(self.store, 'git')
        self.assertEqual(updated['phase'], 'waiting')
        self.assertEqual(updated['requested_at'], start)
        self.assertNotIn('cooldown_until', updated)

    def test_running_maintenance_not_expired_by_wait_deadline(self):
        channels.reserve(self.store, 'autofix:fix', ['data'])
        channels.running(self.store, 'autofix:fix')
        self.assertFalse(channels.reserve(self.store, 'git', channels.GROUPS, time.time()+9999))
        self.assertEqual(channels.read(self.store)['phase'], 'running')

    def test_git_preempts_waiting_autofix_without_extending_deadline(self):
        start = time.time()
        channels.reserve(self.store, 'autofix:fix', ['research'], start)
        self.assertTrue(channels.reserve(self.store, 'git', channels.GROUPS, start + 60))
        state = channels.read(self.store)
        self.assertEqual(state['deadline'], start + 3660)
        self.assertEqual(channels.request(self.store, 'autofix:fix')['deadline'], start + 3600)

    def test_watchdog_can_reconcile_while_git_drains_but_not_during_checkout(self):
        from src.ops.scheduling import worker_bootstrap
        (self.control/'worker-settings.json').write_text(json.dumps({'runtime': str(self.base)}))
        (self.base/'installed.json').write_text(json.dumps(self.config))
        channels.reserve(self.store, 'git', channels.GROUPS)
        self.assertFalse(worker_bootstrap.wait_for_code(self.control, 'lane'))
        self.assertFalse(worker_bootstrap.wait_for_code(self.control, 'watchdog'))
        priority.write(self.store, {'phase': 'checkout', 'target': 'new', 'last_completed': 0})
        self.assertTrue(worker_bootstrap.wait_for_code(self.control, 'watchdog'))

    def test_verified_install_yields_only_automatic_training_and_has_a_fixed_deadline(self):
        from src.ops.scheduling import worker_bootstrap as bootstrap
        with patch.object(channels.time, 'time', return_value=100):
            channels.set_install_git_check(self.store, 'first')
            channels.set_install_git_check(self.store, 'second')
            channels.finish_install_git_check(self.store, 'first')
            self.assertEqual(bootstrap.pending_install_git_check(self.control), 'second')
            self.assertTrue(bootstrap.wait_for_code(self.control, 'training'))
            with self.assertRaisesRegex(maintenance_gate.MaintenanceBusy, 'post-install Git'):
                with self.permit('research'):
                    self.fail('queued training was admitted')
            for kind in ('manual', 'data', 'git'):
                with self.permit(kind):
                    pass
        with patch.object(channels.time, 'time', return_value=280):
            self.assertFalse(bootstrap.wait_for_code(self.control, 'training'))
            with self.permit('research'):
                pass

    def test_all_code_users_block_git_including_independent(self):
        with self.permit('independent'):
            with (self.control/'gate.lock').open('r+') as stream:
                with self.assertRaises(portalocker.LockException):
                    portalocker.lock(stream, portalocker.LOCK_EX | portalocker.LOCK_NB)
        channels.reserve(self.store, 'git', channels.GROUPS)
        with self.permit('independent'):
            pass

    def test_retired_cuda_pause_preserves_queue_and_operator_pause(self):
        from src.ops.scheduling import task_pause
        self.store.enqueue('weekly_update', 100)
        task_pause.control('pause-tasks', self.control)
        marker = self.control / 'cuda-reboot-draining.json'
        marker.touch()
        self.assertTrue(task_pause.paused(self.control))
        self.assertFalse(marker.exists())
        self.assertEqual(task_pause.replay_slots(self.store), {'weekly_update:100'})

    def test_operator_pause_blocks_only_new_automatic_admission(self):
        from src.ops.scheduling.task_pause import control

        def automatic(kind):
            return maintenance_gate.permit(task_class=kind, directory=self.control,
                                           blocking=False, automatic=True)

        with automatic('data'):
            status = control('pause-tasks', self.control)
            self.assertIn('PAUSED', status)
            self.assertIn('busy', status)
        self.assertIn('idle', control('task-pause-status', self.control))
        for kind in ('research', 'data', 'independent', 'git', 'autofix:fix'):
            with self.subTest(kind=kind), self.assertRaisesRegex(maintenance_gate.MaintenanceBusy, 'paused by operator'):
                with automatic(kind):
                    self.fail('Automatic work launched during pause')
        for kind in ('manual', 'independent', 'git'):
            with self.permit(kind):
                pass
        self.assertIn('OPEN', control('resume-tasks', self.control))
        with automatic('research'):
            pass

    def test_paused_workers_leave_research_queue_and_git_untouched(self):
        from src.ops.scheduling import git_update, idle_worklist, task_pause
        from src.proj import MACHINE

        task_pause.control('pause-tasks', self.control)
        with (patch.object(task_pause, 'state_dir', return_value=self.control),
              patch.object(MACHINE, 'platform_server', True),
              patch.object(idle_worklist.patch_admission, 'business_lease') as code,
              patch.object(git_update, '_channel_update') as update):
            self.assertEqual(idle_worklist.worker(), 0)
            self.assertEqual(idle_worklist.dispatch({}), {'idle_worklist': task_pause.PAUSE_REASON})
            self.assertEqual(git_update.check_and_update({})['status'], 'deferred')
            code.assert_not_called()
            update.assert_not_called()

    def test_pause_scopes_admit_the_other_group_and_resume_independently(self):
        from src.ops.scheduling import task_pause

        def automatic(kind):
            return maintenance_gate.permit(task_class=kind, directory=self.control, blocking=False, automatic=True)

        def blocked(kind):
            with self.assertRaisesRegex(maintenance_gate.MaintenanceBusy, 'paused by operator'), automatic(kind):
                self.fail('Paused scope admitted automatic work')

        with patch.object(task_pause, 'time', return_value=1000) as clock:
            task_pause.control('pause-tasks', self.control, scope='business', minutes=60)
            for kind in ('research', 'data', 'independent'):
                blocked(kind)
            for kind in ('git', 'autofix:fix'):
                with automatic(kind):
                    pass
            task_pause.control('pause-tasks', self.control, scope='system', minutes=10)
            blocked('git')
            with patch.object(time, 'time', return_value=1001):
                self.store.enqueue('weekly_update', 100)
            clock.return_value = 1600
            self.assertFalse(task_pause.paused(self.control, scope='system'))
            self.assertEqual(task_pause.replay_slots(self.store), set())
            blocked('data')
            task_pause.control('pause-tasks', self.control, scope='system')
            task_pause.control('resume-tasks', self.control, scope='business')
            self.assertEqual(task_pause.replay_slots(self.store), {'weekly_update:100'})
            with automatic('data'):
                pass
            blocked('git')
            blocked('autofix:fix')

    def test_combined_operator_pause_serializes_with_cli_and_keeps_later_deadlines(self):
        from src.ops.scheduling import task_pause
        from src.ops.scheduling.pause_state import read_pauses

        barrier = Barrier(2)

        def cli():
            barrier.wait(timeout=5)
            task_pause.control('pause-tasks', self.control, scope='business', minutes=60)

        def combined():
            barrier.wait(timeout=5)
            task_pause.control('pause-tasks', self.control, scope='all', minutes=10, keep_later=True)

        with patch.object(task_pause, 'time', return_value=1000), ThreadPoolExecutor(max_workers=2) as pool:
            cli_request, combined_request = pool.submit(cli), pool.submit(combined)
            cli_request.result(timeout=8)
            combined_request.result(timeout=8)
        self.assertEqual(read_pauses(self.control), {
            'business': {'started_at': 1000, 'expires_at': 4600},
            'system': {'started_at': 1000, 'expires_at': 1600},
        })

    def test_combined_pause_cap_leaves_both_active_deadlines_unchanged(self):
        from src.ops.scheduling import task_pause
        from src.ops.scheduling.pause_state import read_pauses

        with patch.object(task_pause, 'time', return_value=1000) as now:
            task_pause.control('pause-tasks', self.control, scope='system', minutes=240)
            now.return_value = 15000
            task_pause.control('pause-tasks', self.control, scope='business', minutes=10)
            before = read_pauses(self.control)
            with self.assertRaisesRegex(ValueError, 'deadline exceeds'):
                task_pause.control('pause-tasks', self.control, scope='all', minutes=20, keep_later=True)
            self.assertEqual(read_pauses(self.control), before)

    def test_legacy_pause_can_resume_one_scope_without_unpausing_the_other(self):
        from src.ops.scheduling import task_pause

        marker = self.control / 'automatic-tasks.paused'
        marker.write_text(json.dumps({'started_at': 1000, 'expires_at': 1600}))
        with patch.object(task_pause, 'time', return_value=1010):
            self.assertTrue(task_pause.paused(self.control, scope='business'))
            self.assertTrue(task_pause.paused(self.control, scope='system'))
            task_pause.control('resume-tasks', self.control, scope='system')
            self.assertFalse(marker.exists())
            self.assertTrue(task_pause.paused(self.control, scope='business'))
            self.assertFalse(task_pause.paused(self.control, scope='system'))

    def test_system_pause_ignores_waiting_updates_but_keeps_checkout_gate(self):
        from src.ops.scheduling import data_maintenance, task_pause, training_maintenance

        channels.reserve(self.store, 'git', channels.GROUPS)
        training_maintenance.publish_request('patch', 'test-version', directory=self.base)
        with (patch.object(task_pause, 'state_dir', return_value=self.control),
              patch.object(data_maintenance, 'runtime_dir', return_value=self.base),
              patch.object(training_maintenance, 'runtime_dir', return_value=self.base),
              patch('src.ops.scheduling.autofix_store.state_dir', return_value=self.control),
              patch('src.ops.scheduling.install_request.current', return_value={}),
              patch('src.proj.util.script.fit_lock.FitLock.production_requested', return_value=False)):
            self.assertEqual(data_maintenance._system_request(), 'patch maintenance')
            self.assertIsNotNone(training_maintenance.maintenance_request('research'))
            task_pause.control('pause-tasks', self.control, scope='system')
            self.assertIsNone(data_maintenance._system_request())
            self.assertIsNone(training_maintenance.maintenance_request('research'))
            priority.write(self.store, {'phase': 'checkout', 'target': 'a' * 40, 'last_completed': 0})
            self.assertEqual(data_maintenance._system_request(), 'Git verification')
            self.assertEqual(channels.blocker(self.store, 'data'), 'Git checkout requires verification')

    def test_operator_pause_preserves_distinct_slots_and_replays_each_once(self):
        from src.ops.scheduling.task_pause import control

        task = 'weekly_update'
        self.config['tasks'][task]['overlap'] = 'skip'

        def register(slot):
            with patch.dict(os.environ, {'LEARNDL_SCHEDULE_SLOT': str(slot)}):
                calendar_lanes.register(task)

        register(100)
        control('pause-tasks', self.control)
        control('pause-tasks', self.control)
        for slot in (101, 101, 102):
            register(slot)
        # The bootstrap can queue a slot before the launcher reaches register.
        self.store.enqueue(task, 103)
        with (patch.object(calendar_lanes, 'runtime_dir', return_value=self.base),
              patch.object(maintenance_gate, 'state_dir', return_value=self.control),
              patch.object(runner.patch_admission, 'admission_reason', return_value=None),
              patch.object(calendar_lanes, 'eligibility', return_value=('ready', '')) as ready,
              patch.object(runner, '_run', return_value=runner.CalendarExit(0)) as launch):
            calendar_lanes.worker(task)
            ready.assert_not_called()
            launch.assert_not_called()
            control('resume-tasks', self.control)
            control('resume-tasks', self.control)
            register(104)
            with patch.object(calendar_lanes, 'active', return_value={'id': 'earlier'}):
                calendar_lanes.worker(task)
            for _ in range(6):
                calendar_lanes.worker(task)
        self.assertEqual([call.kwargs['request_id'] for call in launch.call_args_list],
                         [f'{task}:{slot}' for slot in range(100, 105)])
        self.assertEqual(self.store.scheduled(), [])

    def test_pause_deadline_survives_reopen_and_caps_the_first_pause(self):
        from src.ops.scheduling import task_pause

        control = task_pause.control
        with patch.object(task_pause, 'time', return_value=1000) as clock:
            self.assertIn('10 minutes remaining', control('pause-tasks', self.control))
            clock.return_value += 9 * 60
            self.assertIn('60 minutes remaining', control('pause-tasks', self.control, minutes=60))
            clock.return_value = 1000 + 65 * 60
            self.assertTrue(task_pause.paused(self.control))
            self.assertIn('175 minutes remaining', control('pause-tasks', self.control, minutes=175))
            for minutes in (176, 241, 0, -1, True):
                with self.assertRaises(ValueError):
                    control('pause-tasks', self.control, minutes=minutes)
            self.assertIn('175 minutes remaining', control('task-pause-status', self.control))
            clock.return_value = 1000 + 240 * 60
            self.assertFalse(task_pause.paused(self.control))
            self.assertIn('240 minutes remaining', control('pause-tasks', self.control, minutes=240))

    def test_calendar_worker_replays_expired_pause_without_operator(self):
        from src.ops.scheduling import task_pause

        task = 'weekly_update'
        self.config['tasks'][task]['overlap'] = 'skip'
        with patch.object(time, 'time', return_value=999):
            self.store.enqueue(task, 100)
        with (patch.object(task_pause, 'time', return_value=1000) as clock,
              patch.object(calendar_lanes, 'runtime_dir', return_value=self.base),
              patch.object(maintenance_gate, 'state_dir', return_value=self.control),
              patch.object(runner.patch_admission, 'admission_reason', return_value=None),
              patch.object(calendar_lanes, 'eligibility', return_value=('ready', '')),
              patch.object(runner, '_run', side_effect=[runner.CalendarExit(76), runner.CalendarExit(0)]) as launch):
            task_pause.control('pause-tasks', self.control, minutes=1)
            calendar_lanes.worker(task)
            launch.assert_not_called()
            clock.return_value = 1060
            calendar_lanes.worker(task)
            self.assertEqual(self.store.scheduled(), [('weekly_update:100', task)])
            calendar_lanes.worker(task)
            calendar_lanes.worker(task)
        self.assertEqual([invocation.kwargs['request_id'] for invocation in launch.call_args_list],
                         ['weekly_update:100', 'weekly_update:100'])
        self.assertEqual(self.store.scheduled(), [])

    def test_first_slot_at_pause_deadline_uses_overlap_policy(self):
        from src.ops.scheduling import task_pause

        task = 'weekly_update'
        self.config['tasks'][task]['overlap'] = 'skip'
        self.runs.put({'id': 'live', 'phase': 'starting', 'lock_group': task})
        for start, resume in ((6000, 'timer'), (7200, 'bootstrap'), (8400, 'manual')):
            with (self.subTest(resume=resume),
                  patch.object(time, 'time', return_value=start) as clock,
                  patch.object(task_pause, 'time', side_effect=clock)):
                task_pause.control('pause-tasks', self.control, minutes=1)
                clock.return_value = start + 59
                during = start // 60
                self.store.enqueue(task, during)
                clock.return_value += 1
                after = during + 1
                if resume != 'timer':
                    self.store.enqueue(task, after)  # The bootstrap persists before register acquires the code lease.
                with patch.dict(os.environ, {'LEARNDL_SCHEDULE_SLOT': str(after)}):
                    if resume == 'manual':
                        task_pause.control('resume-tasks', self.control)
                    calendar_lanes.register(task)
                self.assertEqual(task_pause.replay_slots(self.store), {f'{task}:{during}'})
                with self.store.connect(readonly=True) as db:
                    state, = db.execute('SELECT state FROM scheduled WHERE id=?', (f'{task}:{after}',)).fetchone()
                self.assertEqual(state, 'skipped_overlap')
                self.store.schedule_state(f'{task}:{during}', 'complete')

    def test_legacy_marker_expires_and_resume_race_keeps_calendar_slots(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from src.ops.scheduling import task_pause

        marker = self.control / 'automatic-tasks.paused'
        marker.touch()
        os.utime(marker, (1000, 1000))
        with patch.object(time, 'time', return_value=1001):
            self.store.enqueue('weekly_update', 100)
        deadline = 1000 + 240 * 60
        with patch.object(task_pause, 'time', return_value=deadline - 1) as clock:
            self.assertTrue(task_pause.paused(self.control))
            clock.return_value = deadline
            barrier = Barrier(2)

            def expire_at_admission():
                barrier.wait(timeout=5)
                with maintenance_gate.permit(task_class='research', directory=self.control,
                                             automatic=True, blocking=False):
                    pass

            def manual_resume():
                barrier.wait(timeout=5)
                return task_pause.control('resume-tasks', self.control)

            # The nonblocking admission worker may lose the lock to Manual Resume.
            with ThreadPoolExecutor(max_workers=2) as pool:
                expiring = pool.submit(expire_at_admission)
                resuming = pool.submit(manual_resume)
                try:
                    expiring.result(timeout=15)
                except maintenance_gate.MaintenanceBusy:
                    pass
                self.assertIn('OPEN', resuming.result(timeout=15))
            self.assertEqual(task_pause.replay_slots(self.store), {'weekly_update:100'})
            self.assertFalse(task_pause.paused(self.control))
        with patch.dict(os.environ, {'LEARNDL_SCHEDULE_SLOT': '101'}):
            calendar_lanes.register('weekly_update')
        self.assertEqual(len(self.store.scheduled()), 2)

    def test_calendar_registration_dedup_and_overlap(self):
        self.runs.put({'id': 'live', 'phase': 'starting', 'lock_group': 'daily_update'})
        with patch.dict(os.environ, {'LEARNDL_SCHEDULE_SLOT': '100'}):
            calendar_lanes.register('daily_update')
            calendar_lanes.register('daily_update')
            calendar_lanes.register('weekly_update')
        self.assertEqual(self.store.scheduled(), [('weekly_update:100', 'weekly_update')])
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT state FROM scheduled WHERE task='daily_update'").fetchone()[0], 'skipped_overlap')

    def test_manual_nightly_holds_old_timer_lock_until_hard_deadline(self):
        from concurrent.futures import ThreadPoolExecutor
        import signal
        import sys
        from src.proj import MACHINE
        from src.proj.util.script.script_lock import ScriptLockMultiple
        from src.ops.scheduling.nightly_window import NightlyWindow

        task = 'rcquant_sec_none'  # Installed timer still uses the previous name.
        self.config['tasks'][task] = dict(channel='independent', entrypoint=task, lock_group='rcquant_sec_backfill',
                                         enabled=True, overlap='skip', timeout_seconds=None, args=[])
        script = self.root / 'probe.py'
        script.write_text("from pathlib import Path\nimport json, os, sys, time\n"
                          "Path(__file__).with_suffix('.json').write_text(json.dumps("
                          "[sys.argv[1:], os.environ['LEARNDL_NIGHTLY_CUTOFF']]))\ntime.sleep(30)\n")
        args = ['--source=app', '--task_id=manual-test']
        with (patch.object(MACHINE, 'name', 'mengkjin-server'),
              patch.object(sys, 'argv', [str(script), *args]),
              patch.object(runner, 'installed_config', return_value=self.config),
              patch.object(runner, 'RunStore', return_value=self.runs),
              patch.object(runner, 'runtime_dir', return_value=self.base),
              patch.object(maintenance_gate, 'state_dir', return_value=self.control),
              patch.object(runner.patch_admission, 'admission_reason', return_value=None),
              patch.object(ScriptLockMultiple, 'LOCK_DIR', self.base / 'locks'),
              patch.object(runner, 'resolve_entrypoint', return_value=script),
              ThreadPoolExecutor(max_workers=1) as pool):
            cutoff = time.time() + 4
            with patch.object(runner, 'load_window', return_value=NightlyWindow(cutoff, cutoff + 1, ())):
                execution = pool.submit(runner.supervise_nightly_script, 'nightly_maintenance')
                while not script.with_suffix('.json').exists():
                    if execution.done():
                        execution.result()
                    self.assertLess(time.time(), cutoff, 'fixture did not start before cutoff')
                    time.sleep(.02)
                self.assertEqual(json.loads(script.with_suffix('.json').read_text()), [args, str(cutoff)])
                calendar_lanes.register(task)
                with self.store.connect() as db:
                    self.assertEqual(db.execute('SELECT state FROM scheduled WHERE task=?', (task,)).fetchone(),
                                     ('skipped_overlap',))
                self.assertFalse(self.store.scheduled())
                with self.assertRaises(SystemExit) as stopped:
                    execution.result(timeout=12)
                self.assertEqual(stopped.exception.code, 128 + signal.SIGKILL)
                run, = self.runs.active()
                self.assertLess(run['nightly_admitted_at'], cutoff)
                self.assertEqual(run['hard_deadline'], cutoff + 1)
                self.assertGreaterEqual(run['kill_at'], run['hard_deadline'])

    def test_waiting_requests_coalesce_without_duplicate_execution(self):
        for slot in ('100', '101'):
            with patch.dict(os.environ, {'LEARNDL_SCHEDULE_SLOT': slot}):
                calendar_lanes.register('weekly_update')
        self.assertEqual(self.store.scheduled(), [('weekly_update:101', 'weekly_update')])
        with patch.object(calendar_lanes, 'eligibility', return_value=('ready', '')), \
             patch.object(calendar_lanes, 'runtime_dir', return_value=self.base), \
             patch.object(runner.patch_admission, 'admission_reason', return_value=None), \
             patch.object(maintenance_gate, 'state_dir', return_value=self.control), \
             patch.object(runner, '_run', return_value=runner.CalendarExit(0)) as run:
            calendar_lanes.worker('weekly_update')
            calendar_lanes.worker('weekly_update')
        run.assert_called_once_with('weekly_update', code_fd=ANY, request_id='weekly_update:101', config_snapshot=self.config)

    def test_production_and_daily_preserve_requests_on_each_side_of_overlap(self):
        tasks = self.config['tasks']
        tasks['daily_update']['overlap'] = 'wait'
        tasks['production_model_update'] = dict(tasks['daily_update'])
        tasks['daily_update_force'] = dict(tasks['daily_update'])
        self.runs.put({'id': 'daily', 'task': 'daily_update', 'phase': 'starting', 'lock_group': 'daily_update'})
        with patch.dict(os.environ, {'LEARNDL_SCHEDULE_SLOT': '10'}):
            calendar_lanes.register('production_model_update')

        with (patch.object(calendar_lanes, 'eligibility', return_value=('ready', '')),
              patch.object(calendar_lanes, 'runtime_dir', return_value=self.base),
              patch.object(runner.patch_admission, 'admission_reason', return_value=None),
              patch.object(maintenance_gate, 'state_dir', return_value=self.control),
              patch.object(runner, '_run', side_effect=[runner.CalendarExit(code) for code in (76, 0, 0)]) as run):
            calendar_lanes.worker('production_model_update')
            run.assert_not_called()
            self.assertEqual(self.store.scheduled(), [('production_model_update:10', 'production_model_update')])

            self.runs.put(dict(self.runs.get('daily'), phase='complete'))
            calendar_lanes.worker('production_model_update')  # Late lock conflict, still queued.
            self.assertEqual(self.store.scheduled(), [('production_model_update:10', 'production_model_update')])
            calendar_lanes.worker('production_model_update')
            self.assertEqual(self.store.scheduled(), [])

            self.runs.put({'id': 'production', 'task': 'production_model_update',
                           'phase': 'starting', 'lock_group': 'daily_update'})
            with patch.dict(os.environ, {'LEARNDL_SCHEDULE_SLOT': '230'}):
                calendar_lanes.register('daily_update_force')
            calendar_lanes.worker('daily_update_force')
            self.assertEqual(run.call_count, 2)
            self.assertEqual(self.store.scheduled(), [('daily_update_force:230', 'daily_update_force')])
            self.runs.put(dict(self.runs.get('production'), phase='complete'))
            calendar_lanes.worker('daily_update_force')
            self.assertEqual(run.call_count, 3)
            self.assertEqual(self.store.scheduled(), [])

    def test_production_deferred_attempt_requeues_then_skip_consumes_slot(self):
        task = 'production_model_update'
        key = f'{task}:10'
        self.config['tasks'][task] = dict(self.config['tasks']['daily_update'], overlap='wait')
        with patch.dict(os.environ, LEARNDL_SCHEDULE_SLOT='10'):
            calendar_lanes.register(task)

        def state():
            with self.store.connect() as db:
                return db.execute('SELECT state FROM scheduled WHERE id=?', (key,)).fetchone()[0]

        with (patch.object(calendar_lanes, 'eligibility', return_value=('ready', '')),
              patch.object(calendar_lanes, 'runtime_dir', return_value=self.base),
              patch.object(runner.patch_admission, 'admission_reason', return_value=None),
              patch.object(maintenance_gate, 'state_dir', return_value=self.control),
              patch.object(runner, '_run', side_effect=[runner.CalendarExit(75, 'paused', 'Data stale'),
                                                        runner.CalendarExit(0, 'skipped', 'No due models')]) as run,
              patch.object(calendar_lanes, 'observation', wraps=calendar_lanes.observation) as observe):
            calendar_lanes.worker(task)
            self.assertEqual(state(), 'queued')
            self.assertEqual(observe.call_args.kwargs['reason'], 'Data stale')
            calendar_lanes.worker(task)
            self.assertEqual(state(), 'skipped')
            self.assertEqual(observe.call_args.kwargs['reason'], 'No due models')
            calendar_lanes.worker(task)
            self.assertEqual(run.call_count, 2)

    def test_production_waits_for_current_trade_data(self):
        from src.proj import CALENDAR
        self.config['tasks']['production_model_update'] = dict(self.config['tasks']['daily_update'])
        with (patch.object(CALENDAR, 'update_to', return_value=20261124),
              patch.object(CALENDAR, 'td', return_value=20261124),
              patch.object(CALENDAR, 'updated', return_value=20261123) as updated):
            self.assertEqual(calendar_lanes.eligibility('production_model_update', 'production_model_update:10',
                                                       self.config)[0], 'waiting')
            updated.return_value = 20261124
            self.assertEqual(calendar_lanes.eligibility('production_model_update', 'production_model_update:10',
                                                       self.config)[0], 'ready')

    def test_rcquant_window_dependency_and_expiry(self):
        def stamp(date: str) -> float:
            return datetime.fromisoformat(date).replace(tzinfo=ZoneInfo('Asia/Shanghai')).timestamp()
        key = f"rcquant_sec_backfill:{int(stamp('2026-10-30T21:01')//60)}"
        with patch('src.data.download.other_source.rcquant.bar_min.daily_update_succeeded_today', return_value=False) as daily:
            self.assertEqual(calendar_lanes.eligibility('rcquant_sec_backfill', key, self.config, stamp('2026-10-30T21:01'))[0], 'waiting')
            daily.return_value = True
            self.assertEqual(calendar_lanes.eligibility('rcquant_sec_backfill', key, self.config, stamp('2026-10-30T22:01'))[0], 'ready')
            self.assertEqual(calendar_lanes.eligibility('rcquant_sec_backfill', key, self.config, stamp('2026-10-31T07:24'))[0], 'expired')

    def test_missing_channel_state_fails_closed(self):
        with self.store.connect() as db:
            db.execute('DELETE FROM metadata WHERE key=?', (channels.KEY,))
        with self.assertRaisesRegex(RuntimeError, 'Channel state missing'):
            with self.permit('data'):
                pass

    def test_fetch_up_to_date_does_not_reserve_or_acquire_exclusive(self):
        from src.ops.scheduling import git_update
        def git(root, args, deadline, **kwargs):
            return 'same' if args[0] == 'rev-parse' else ''
        channels.set_install_git_check(self.store, 'installation')
        with patch.object(git_update, 'runtime_dir', return_value=self.base), \
             patch('src.ops.scheduling.autofix_store.state_dir', return_value=self.control), \
             patch('src.ops.scheduling.checkout.repository_blocker', return_value=None), \
             patch('src.ops.scheduling.checkout.run_git', side_effect=git), \
             patch.object(maintenance_gate, 'permit', side_effect=AssertionError('must not reserve')):
            result = git_update._channel_update(self.root, {'enabled': True})
        self.assertEqual(result['status'], 'up_to_date')
        self.assertIsNone(channels.pending_install_git_check(self.control))
        self.assertEqual(channels.read(self.store)['phase'], 'idle')
        self.assertFalse((self.base / 'training-git-request.json').exists())

    def test_post_install_dirty_diverged_and_network_error_release_training(self):
        from src.ops.scheduling import git_update

        for dirty, failure, status in [('dirty tree', None, 'deferred'),
                                       (None, git_update.GitUpdateError('fetch timeout'), 'error'),
                                       (None, None, 'deferred')]:
            with (self.subTest(dirty=dirty, failure=failure),
                  patch.object(git_update, 'runtime_dir', return_value=self.base),
                  patch('src.ops.scheduling.autofix_store.state_dir', return_value=self.control),
                  patch('src.ops.scheduling.checkout.repository_blocker', return_value=dirty),
                  patch('src.ops.scheduling.checkout.run_git', side_effect=failure or ['', 'remote', "__version__ = '0.7.3'", '', 'local', 'other'])):
                channels.set_install_git_check(self.store, 'installation')
                self.assertEqual(git_update._channel_update(self.root, {'enabled': True})['status'], status)
                self.assertIsNone(channels.pending_install_git_check(self.control))

    def test_available_git_target_waits_for_real_code_reader(self):
        from src.ops.scheduling import git_update
        from src.ops.version_patch import VERSION_FILE
        versions = {'old': '0.7.2', 'new': '0.7.3'}

        def git(root, args, deadline, **kwargs):
            if args[:2] == ['rev-parse', 'HEAD'] or args[0] == 'merge-base':
                return 'old'
            if args[0] in ('log', 'ls-tree'):
                return ''
            if args[0] == 'diff':
                return VERSION_FILE if versions else ''
            if args[0] == 'show':
                ref = args[1].split(':')[0]
                if ref not in versions:
                    raise git_update.GitUpdateError('Missing version file')
                return f"__version__ = '{versions[ref]}'"
            return 'new'
        with patch.object(git_update, 'runtime_dir', return_value=self.base), \
             patch('src.ops.scheduling.autofix_store.state_dir', return_value=self.control), \
             patch.object(maintenance_gate, 'state_dir', return_value=self.control), \
             patch('src.ops.scheduling.checkout.repository_blocker', return_value=None), \
             patch('src.ops.scheduling.checkout.run_git', side_effect=git), \
             patch.object(git_update, '_contract_blocker', return_value=None) as compatibility, \
             patch.object(git_update, '_admitted_update') as update, \
             (self.control/'gate.lock').open('r+') as stream:
            channels.set_install_git_check(self.store, 'installation')
            portalocker.lock(stream, portalocker.LOCK_SH)
            marker = self.base / 'training-git-request.json'
            compatibility.return_value = 'Worker contract migration required before checkout: queue (1 -> 2)'
            self.assertEqual(git_update._channel_update(self.root, {'enabled': True})['status'], 'blocked')
            self.assertFalse(marker.exists())
            self.assertEqual(channels.read(self.store)['phase'], 'idle')
            compatibility.return_value = None
            channels.set_install_git_check(self.store, 'installation')
            versions['new'] = '0.7.1'
            self.assertEqual(git_update._channel_update(self.root, {'enabled': True})['status'], 'blocked')
            self.assertFalse(marker.exists())
            channels.set_install_git_check(self.store, 'installation')
            for new, stop in [('0.7.3', True), ('0.7.2', False), (None, False)]:
                with self.subTest(version=new):
                    if new is None:
                        versions.clear()
                    else:
                        versions['new'] = new
                    result = git_update._channel_update(self.root, {'enabled': True})
                    self.assertEqual(result['status'], 'deferred')
                    self.assertEqual(channels.pending_install_git_check(self.control), 'installation')
                    self.assertEqual(marker.exists(), stop)
                    if stop:
                        self.assertIn('"id": "new"', marker.read_text())
            # Releasing an ordinary request must not erase the previous upgrade cooldown.
            channels.release(self.store, 'git')
            versions.update(old='0.7.2', new='0.7.4')
            result = git_update._channel_update(self.root, {'enabled': True})
            self.assertIn('target changed', result['reason'])
            self.assertFalse(marker.exists())
            update.assert_not_called()
        self.assertEqual(channels.request(self.store, 'git')['phase'], 'waiting')
        self.assertEqual(channels.read(self.store)['phase'], 'idle')

    def _window(self, *, target='pinned', kind='experimental'):
        from src.ops.scheduling import upgrade_window
        return upgrade_window.reserve(self.store, self.base, 'head', target, kind, 60, lambda: True)

    def _automatic(self, lane):
        return maintenance_gate.permit(task_class=lane, directory=self.control, blocking=False, automatic=True)

    def test_release_and_experiment_priority_keep_one_calendar_request_and_resume(self):
        from src.ops.scheduling import data_maintenance, training_maintenance as training, idle_worklist
        self.enterContext(patch('src.ops.scheduling.autofix_store.state_dir', return_value=self.control))
        self.enterContext(patch.object(maintenance_gate, 'state_dir', return_value=self.control))
        self.enterContext(patch.object(runner.patch_admission, 'admission_reason', return_value=None))
        for module in (data_maintenance, training, calendar_lanes):
            self.enterContext(patch.object(module, 'runtime_dir', return_value=self.base))
        self.enterContext(patch.object(calendar_lanes, 'eligibility', return_value=('ready', '')))
        self.enterContext(patch('src.ops.scheduling.task_pause.paused', return_value=False))
        self.enterContext(patch('src.ops.scheduling.research_pause.blocks_kind', return_value=False))
        for index, kind in enumerate(('formal', 'experimental')):
            self.runs.put(dict(id='fit', phase='running', owner='idle_worklist'))
            self.runs.put(dict(id='maintenance', phase='running', owner=data_maintenance.TASK))
            self.assertIsNone(self._window(kind=kind))
            with (patch.dict(os.environ, {'LEARNDL_SCHEDULE_SLOT': str(100 + index)}),
                  patch.object(runner, '_run', return_value=runner.CalendarExit(0)) as run):
                calendar_lanes.register('daily_update')
                calendar_lanes.worker('daily_update')
                run.assert_not_called()
                key = f'daily_update:{100 + index}'
                self.assertEqual(self.store.scheduled(), [(key, 'daily_update')])
                for lane in ('research', 'data', 'independent', 'calendar'):
                    with self.assertRaisesRegex(maintenance_gate.MaintenanceBusy, 'Git upgrade'), self._automatic(lane):
                        self.fail('new business admitted')
                with self.permit('manual'), self._automatic('git'):
                    pass
                guard = data_maintenance.checkpoint()
                try:
                    with self.assertRaisesRegex(data_maintenance.MaintenanceYield, 'git maintenance'):
                        guard()
                finally:
                    guard.close()
                request = training.maintenance_request('research')
                assert request is not None
                self.assertEqual(request['id'], 'pinned')
                ticket = dict(id=kind, maintenance=request, worklist=None, managed_parent=None,
                              schedule_name='model', email=False)
                training.enqueue(training.TrainingPaused(ticket))
                self.runs.put(dict(id='fit', phase='finished'))
                self.runs.put(dict(id='maintenance', phase='finished'))
                channels.release(self.store, 'git')
                training.publish_request('git', directory=self.base)
                for _ in range(2):
                    calendar_lanes.worker('daily_update')
                run.assert_called_once_with('daily_update', code_fd=ANY, request_id=key, config_snapshot=self.config)
                with self._automatic('research'):
                    candidate = next(training.candidates(self.runs))
                    self.assertEqual(candidate['id'], kind)
                    idle_worklist._queue(candidate, self.runs, {})
                    self.assertEqual(list(training.candidates(self.runs)), [])

    def test_window_waits_for_nightly_daily_and_non_checkpointable_tasks(self):
        marker = self.base / 'training-git-request.json'
        for task in ('daily_update', 'weekly_update', 'nightly_maintenance', 'rcquant_sec_backfill', 'other'):
            self.runs.put(dict(id='run', task=task, phase='running'))
            self.assertIn(task, str(self._window()))
            self.assertFalse(marker.exists())
            with self._automatic('research'):
                pass
        self.runs.put(dict(id='run', owner='idle_worklist', task_kind='factor_sequence', phase='running'))
        self.assertIn('non-interruptible', str(self._window()))
        self.runs.put(dict(id='run', phase='finished'))
        self.assertIsNone(self._window())
        self.assertTrue(marker.exists())

    def test_training_admission_distinguishes_resumable_manual_fit_from_production(self):
        import psutil
        state = self.base / 'training-scheduler.json'
        row = dict(pid=os.getpid(), process_created=psutil.Process().create_time(), phase='active',
                   kind='production', checkpointable=False)
        with channels.leases(self.store, 'manual'):
            state.write_text(json.dumps({'requests': {'fit': row}}))
            self.assertIn('non-interruptible training', str(self._window()))
            row.update(kind='manual', checkpointable=True)
            state.write_text(json.dumps({'requests': {'fit': row}}))
            self.assertIsNone(self._window())
        self.assertTrue((self.base / 'training-git-request.json').exists())

    def test_upgrade_respects_inflight_lease_and_failed_probe_backoff(self):
        from src.ops.scheduling import upgrade_window, worker_bootstrap
        marker = self.base / 'training-git-request.json'
        with channels.leases(self.store, 'research'):
            self.assertIn('lease', str(self._window()))
            self.assertFalse(marker.exists())
            self.runs.put(dict(id='fit', phase='running', owner='idle_worklist'))
            self.assertIsNone(self._window())
            self.runs.put(dict(id='fit', phase='finished'))
        channels.release(self.store, 'git')
        with channels.leases(self.store, 'independent'):
            self.assertIn('lease', str(self._window()))
            self.assertFalse(marker.exists())
        self.assertIsNone(self._window())
        self.assertFalse(worker_bootstrap.code_pending(self.control))
        self.assertIn('changed', str(upgrade_window.reserve(
            self.store, self.base, 'head', 'pinned', 'formal', 60, lambda: False)))
        self.assertFalse(marker.exists())
        self.assertIn('changed', str(self._window()))
        with self._automatic('data'):
            pass
        self.assertFalse(channels.request(self.store, 'git')['version_upgrade'])

    def test_window_deadline_lost_worker_changed_target_and_cooldown(self):
        from src.ops.scheduling import upgrade_window
        marker = self.base / 'training-git-request.json'
        start = time.time()
        with patch('time.time', return_value=start) as clock:
            self.assertIsNone(self._window())
            for offset in range(60, 3600, 60):
                clock.return_value = start + offset
                self.assertIsNone(self._window())
            self.assertEqual(json.loads(marker.read_text())['expires_at'], start + 3600)
            with self.assertRaises(maintenance_gate.MaintenanceBusy), self._automatic('data'):
                self.fail()
            clock.return_value = start + 3600
            with self._automatic('data'):
                pass
            self.assertIn('timed out', str(self._window()))
            self.assertFalse(marker.exists())
            clock.return_value += 899
            self.assertIn('timed out', str(self._window()))
            clock.return_value += 1
            self.assertIsNone(self._window())
            clock.return_value += 181
            self.assertFalse(upgrade_window.active(channels.request(self.store, 'git'), clock.return_value))
            with self._automatic('research'):
                pass
            self.assertIn('heartbeat', str(self._window()))
            clock.return_value += 900
            self.assertIsNone(self._window())
            self.assertIn('target changed', str(self._window(target='other')))
            self.assertFalse(marker.exists())
            with self._automatic('data'):
                pass

    def test_scoped_autofix_does_not_wait_for_independent_channel(self):
        with channels.leases(self.store, 'independent'):
            channels.reserve(self.store, 'autofix:repair', ['research', 'data'])
            with self.permit('autofix:repair'):
                pass

    def test_inherited_lane_descriptor_keeps_research_busy(self):
        import subprocess
        import sys
        with self.permit('research'):
            child = subprocess.Popen([sys.executable, '-c', 'import sys; print("ready",flush=True); sys.stdin.readline()'],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     pass_fds=maintenance_gate.pass_fds(), text=True)
            stdout = child.stdout
            if stdout is None:
                raise AssertionError('child stdout was not captured')
            self.assertEqual(stdout.readline().strip(), 'ready')
        try:
            channels.reserve(self.store, 'autofix:repair', ['research'])
            with self.assertRaises(maintenance_gate.MaintenanceBusy):
                with self.permit('autofix:repair'):
                    pass
        finally:
            child.communicate('done\n', timeout=10)
        with self.permit('autofix:repair'):
            pass
