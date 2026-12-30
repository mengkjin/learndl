"""Idle dispatch, durable supervision and shared fit occupancy without GPUs."""
from __future__ import annotations

from src.ops import version_patch

__all__ = [
    'require_candidate',
    'IdleTest',
    'FitOccupancyTest',
]

import os
import signal
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

import portalocker

from src.ops.scheduling.worklists import version
from src.ops.scheduling.worklist_state import WorklistState
from src.ops.scheduling import idle_queue, idle_worklist as idle
from src.ops.scheduling import process_scope, run_notifications, run_store, runtime
from src.ops.scheduling.config import load_config
from src.ops.scheduling.installer import build_plan, validate_unit
from src.proj import PATH
from src.proj.util.script import FitLock, FitLockNN
from src.res.model.lifecycle import training_history
from src.res.model.config.schedule import ScheduleConfig


def require_candidate(store):
    request = idle.candidate(store)
    if not isinstance(request, dict):
        raise AssertionError('expected an idle candidate')
    return request


class IdleTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(patch.object(PATH, 'lc_machine', self.root))
        self.enterContext(patch.object(idle_queue, 'runtime_dir', return_value=self.root))
        self.enterContext(patch.object(idle, 'runtime_dir', return_value=self.root))
        self.enterContext(patch.object(idle.patch_admission, 'admission_reason', return_value=None))
        self.enterContext(patch.object(run_store, 'runtime_dir', return_value=self.root))
        self.enterContext(patch.object(training_history, 'git', return_value='test-commit'))
        self.worklist = self.root / 'worklists' / 'main.yaml'
        self.worklist.parent.mkdir()
        self.worklist.write_text('fit: [first, second]\nresume: true\nforce: true\n')
        self.enterContext(patch.object(PATH, 'sched_worklists', self.worklist.parent))
        self.enterContext(patch('src.ops.scheduling.worklists.git_time', return_value=1))
        self.schedule = self.root / 'schedule.yaml'
        self.schedule.write_text('model.module: gru\n')
        self.enterContext(patch.object(ScheduleConfig, 'find_path', return_value=self.schedule))
        self.store = run_store.RunStore()
        self.enterContext(patch.object(idle, 'idle_reason', return_value=None))
        self.folder = self.root / 'model'
        self.folder.mkdir()
        self.options = {'enabled': True, 'progress_timeout_seconds': 43200}
        self.enterContext(patch('src.res.model.lifecycle.manager.ModelLifecycle.inspect_registered', side_effect=AssertionError('idle worker checked production')))

    def test_retired_nn_ab_defers_queued_requests_and_preserves_history(self):
        records = [
            {'task_kind': 'nn_metrics_ab', 'phase': phase}
            for phase in ('queued', 'running', 'success')
        ]
        store = Mock(owned=Mock(return_value=records))
        idle._defer_retired_requests(store)
        self.assertEqual([run['phase'] for run in records], ['deferred', 'running', 'success'])
        self.assertIn('retired', records[0]['blocked_by'])
        store.put.assert_called_once_with(records[0])

    def test_discover_upgrade_while_worklist_runs_and_deduct_only_its_gpu_memory(self):
        from src.ops.scheduling import model_lifecycle, training_scheduler

        self.store.put({'id': 'busy', 'owner': idle_queue.OWNER, 'phase': 'running'})
        promotion = {'task': 'promotion:research', 'version': 'new'}
        with (patch.object(training_scheduler, 'policy', return_value=('unified', False)),
              patch.object(training_scheduler, 'active_idle_runs', return_value=('busy',)),
              patch.object(training_scheduler, 'discover_promotion') as discover,
              patch.object(idle, 'members', return_value=[SimpleNamespace(pid=123)]),
              patch.object(model_lifecycle, 'candidate', return_value=promotion)):
            self.assertEqual(idle.dispatch(self.options, self.store)['idle_worklist'], 'queued or active')
            discover.assert_called_once_with(promotion, True)
        with (patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0'}),
              patch.object(idle.subprocess, 'run', side_effect=[
                  SimpleNamespace(stdout='0, GPU-device, 800, 1000\n'),
                  SimpleNamespace(stdout='GPU-device, 123, 640\nGPU-device, 456, 100\nGPU-other, 123, 500\n'),
              ])):
            self.assertAlmostEqual(idle.gpu_memory_percent(releasing={123}), 16.)

    def test_promotion_in_idle_lane_precedes_worklist_and_reports_accepted_identity(self):
        from src.ops.scheduling import model_lifecycle
        from src.proj import Const
        from src.res.model.lifecycle import lifecycle_promotion
        from unittest.mock import PropertyMock

        name = 'gru@research'
        plan = {'version': 'owned-upgrade', 'stage': 'production', 'name': name}
        config = {'lifecycle': {name: {'stage': 'production'}, 'gru@live': {'start': 20200102}}}
        with (patch.object(type(Const.Model), 'strategies', new_callable=PropertyMock, return_value=config),
              patch.object(lifecycle_promotion, 'plan', return_value=plan) as inspect,
              patch.object(lifecycle_promotion, 'execute', return_value='gru@research@2')):
            self.assertEqual(idle.dispatch(self.options, self.store)['queued'], f'promotion:{name}')
            request, = self.store.owned(idle_queue.OWNER)
            self.assertEqual(request['task_kind'], model_lifecycle.TASK)
            inspect.assert_called_once_with(name, {'stage': 'production'})
            self.assertEqual(model_lifecycle.execute(request, self.store), 0)
            request.update(phase='complete', returncode=0, started_at=1)
            self.store.put(request)
            runtime.finish_idle_event(self.store, request, 'Process finished.')
            runtime.finish_idle_event(self.store, request, 'Duplicate finish.')
            sender = Mock(return_value=True)
            with patch('src.ops.tasks.task.TaskDatabase'), patch.object(idle_queue, 'settings', return_value={}):
                self.assertTrue(run_notifications.deliver_timeout_events(sender, self.store))
            sender.assert_called_once()
            self.assertIn('Model Lifecycle', sender.call_args.args[0])
            self.assertIn('Accepted candidate: gru@research@2', sender.call_args.args[1])
            self.assertIsNone(model_lifecycle.candidate(self.store, self.options))

    def save_success(self, name='first'):
        WorklistState(name).save(status='success', revisions=WorklistState.revisions(name), model_path=str(self.folder))

    def test_missing_schedules_after_valid_candidate_are_all_reported(self):
        self.worklist.write_text('fit: [first, mincr, missing, mincr]\nforce: true\n')
        with patch.object(ScheduleConfig, 'find_path', side_effect=lambda name: self.schedule if name == 'first' else None):
            result = idle.dispatch(self.options, self.store)
        self.assertEqual(result['queued'], 'first')
        self.assertEqual(result['missing_schedules'], ['mincr', 'missing'])
        self.assertEqual(len(self.store.owned(idle_queue.OWNER)), 1)
        sender = Mock(return_value=True)
        with patch('src.ops.tasks.task.TaskDatabase') as database:
            self.assertTrue(run_notifications.deliver_timeout_events(sender, self.store))
            database.assert_not_called()
        sender.assert_called_once()
        subject, body = sender.call_args.args
        self.assertIn('configuration error', subject)
        for detail in ('mincr, missing', str(self.worklist), 'test-commit', str(PATH.sched),
                       str(PATH.sched_shared), 'Rerun mark: none'):
            self.assertIn(detail, body)

    def test_completed_standalone_request_skips_yaml_and_preserves_history(self):
        state = WorklistState('old')
        state.request_training('old-request', allow_unlisted=True)
        self.save_success('old')
        marker, completion = state.request_path.read_bytes(), state.path.read_bytes()
        # Worklist/reset/model-directory changes must not revive the same request.
        self.worklist.write_text('fit: []\nforce: true\nrerun_mark: 99\n')
        (state.root / 'reset.json').write_text('{"generation": "new-reset"}')
        self.folder.rmdir()
        self.schedule.unlink()
        with patch.object(ScheduleConfig, 'find_path', side_effect=AssertionError('YAML lookup')), \
             patch.object(self.store, 'event') as event:
            result = idle.dispatch(self.options, self.store)
            self.assertNotIn('queued', result)
            self.assertNotIn('missing_schedules', result)
            event.assert_not_called()
            # A fresh state/store instance behaves identically after restart.
            self.assertEqual(WorklistState.requested_schedules(), [])
            self.assertIsNone(idle.candidate(run_store.RunStore(self.store.path)))
        self.assertEqual(state.request_path.read_bytes(), marker)
        self.assertEqual(state.path.read_bytes(), completion)

    def test_completed_request_in_current_worklist_still_checks_yaml(self):
        state = WorklistState('first')
        state.request_training('done', allow_unlisted=True)
        self.save_success('first')
        with patch.object(ScheduleConfig, 'find_path', return_value=None) as lookup:
            _, _, missing = idle.worklist_schedules(self.store)
        self.assertIn('first', missing)
        lookup.assert_any_call(name='first')
        # With valid YAML, normal worklist revision rules still apply.
        self.worklist.write_text('fit: [first]\nforce: false\nrerun_mark: 2\n')
        self.assertEqual(require_candidate(self.store)['task'], 'first')

    def test_new_standalone_request_after_success_is_checked_and_eligible(self):
        state = WorklistState('old')
        state.request_training('request-1', allow_unlisted=True)
        self.save_success('old')
        state.request_training('request-2', allow_unlisted=True)
        self.worklist.write_text('fit: []\n')
        with patch.object(ScheduleConfig, 'find_path', return_value=None) as lookup:
            _, _, missing = idle.worklist_schedules(self.store)
        self.assertEqual(missing, ['old'])
        lookup.assert_called_once_with(name='old')
        self.assertEqual(require_candidate(self.store)['task'], 'old')

    def test_unfinished_or_unmatched_standalone_request_still_checks_yaml(self):
        state = WorklistState('old')
        state.request_training('request-1', allow_unlisted=True)
        revisions = WorklistState.revisions('old')
        self.worklist.write_text('fit: []\n')
        archive = self.root / 'schedule' / 'archive'
        archive.mkdir(parents=True)
        (archive / 'old.yaml').write_text('model.module: gru\n')
        for status in (None, 'running', 'failed', 'success'):
            with self.subTest(status=status):
                if status is not None:
                    # A legacy success without a request ID cannot certify this request.
                    state.save(status=status, revisions={} if status == 'success' else revisions)
                with patch.object(PATH, 'sched', archive.parent / 'current'), \
                     patch.object(ScheduleConfig, 'find_path', return_value=None) as lookup:
                    _, _, missing = idle.worklist_schedules(self.store)
                self.assertEqual(missing, ['old'])
                lookup.assert_called_once_with(name='old')

    def test_missing_schedule_reports_while_gpu_busy_or_another_run_active(self):
        for active in (False, True):
            with self.subTest(active=active):
                if active:
                    self.store.put(dict(id='existing', owner=idle_queue.OWNER, task='old', phase='running'))
                with patch.object(ScheduleConfig, 'find_path', return_value=None), \
                     patch.object(idle, 'idle_reason', return_value='GPU memory busy: 30.0%'):
                    result = idle.dispatch(self.options, self.store)
                self.assertEqual(result['missing_schedules'], ['first', 'second'])
                self.assertEqual(result['idle_worklist'], 'queued or active' if active else 'GPU memory busy: 30.0%')
        sender = Mock(return_value=True)
        self.assertTrue(run_notifications.deliver_timeout_events(sender, self.store))
        sender.assert_called_once()

    def test_missing_schedule_mail_retries_and_deduplicates_across_restart(self):
        with patch.object(ScheduleConfig, 'find_path', return_value=None):
            idle.dispatch(self.options, self.store)
            sender = Mock(side_effect=[False, OSError('SMTP unavailable'), True])
            self.assertFalse(run_notifications.deliver_timeout_events(sender, self.store))
            self.assertFalse(run_notifications.deliver_timeout_events(sender, self.store))
            restarted = run_store.RunStore(self.store.path)
            idle.dispatch(self.options, restarted)
            self.assertTrue(run_notifications.deliver_timeout_events(sender, restarted))
            idle.dispatch(self.options, restarted)
            self.assertTrue(run_notifications.deliver_timeout_events(sender, restarted))
            self.assertEqual(sender.call_count, 3)
            self.assertEqual(restarted.owned(idle_queue.OWNER), [])
            # A new worklist revision can notify again if it is still invalid.
            self.worklist.write_text(self.worklist.read_text() + '# new revision\n')
            idle.dispatch(self.options, restarted)
            sender.side_effect = None
            sender.return_value = True
            self.assertTrue(run_notifications.deliver_timeout_events(sender, restarted))
            self.assertEqual(sender.call_count, 4)

    def test_adding_missing_config_allows_training_without_failure_suppression(self):
        self.worklist.write_text('fit: [first]\n')
        with patch.object(ScheduleConfig, 'find_path', return_value=None):
            result = idle.dispatch(self.options, self.store)
        self.assertEqual(result['missing_schedules'], ['first'])
        sender = Mock(return_value=True)
        run_notifications.deliver_timeout_events(sender, self.store)
        result = idle.dispatch(self.options, self.store)
        self.assertEqual(result['queued'], 'first')
        self.assertNotIn('missing_schedules', result)
        run_notifications.deliver_timeout_events(sender, self.store)
        sender.assert_called_once()

    def test_one_queued_task_no_duplicate_and_force_once(self):
        first = idle.dispatch(self.options, self.store)
        self.assertEqual(first['queued'], 'first')
        later = idle.dispatch(self.options, self.store)
        self.assertIn('idle_worklist', later)
        self.assertEqual(first['gpu_waiting']['queued_id'], later['gpu_waiting']['queued_id'])
        self.assertGreaterEqual(later['gpu_waiting']['checked_at'], first['gpu_waiting']['checked_at'])
        with patch.object(idle, 'idle_reason', return_value='production demand'):
            self.assertNotIn('gpu_waiting', idle.dispatch(self.options, self.store))
        self.assertEqual(len(self.store.owned(idle_queue.OWNER)), 1)
        request = self.store.owned(idle_queue.OWNER)[0]
        self.assertEqual(request['rerun_mark'], 'none')
        request.update(phase='complete')
        self.store.put(request)
        self.save_success()
        self.assertEqual(idle.dispatch(self.options, self.store)['queued'], 'second')

    def test_rerun_mark_change_retrains_and_appears_in_mail(self):
        self.worklist.write_text('fit: [first]\nresume: false\nforce: false\nrerun_mark: 0\n')
        self.assertEqual(idle.dispatch(self.options, self.store)['queued'], 'first')
        request = self.store.owned(idle_queue.OWNER)[0]
        self.assertEqual(request['rerun_mark'], '0')
        request.update(phase='complete')
        self.store.put(request)
        self.save_success()
        self.assertIn('idle_worklist', idle.dispatch(self.options, self.store))
        self.worklist.write_text('fit: [first]\nresume: false\nforce: false\nrerun_mark: 1\n')
        self.assertEqual(idle.dispatch(self.options, self.store)['queued'], 'first')
        request = [run for run in self.store.owned(idle_queue.OWNER) if run['phase'] == 'queued'][0]
        self.assertEqual(request['rerun_mark'], '1')
        request.update(started_at=10, timeout_seconds=None)
        self.store.put(request)
        self.store.event(request, 'started', 'Automatic schedule process started.')
        sender = Mock(return_value=True)
        with patch('src.ops.tasks.task.TaskDatabase'):
            self.assertTrue(run_notifications.deliver_timeout_events(sender, self.store))
        self.assertIn('Rerun mark: 1', sender.call_args.args[1])

    def test_reset_worklist_invalidates_success_and_failure_once(self):
        self.worklist.write_text('fit: [first, second]\nresume: false\nforce: false\n')
        original = self.worklist.read_bytes()
        self.save_success('first')
        self.store.put(dict(id='failed', owner=idle_queue.OWNER, task='second', phase='error',
                            version=version(WorklistState.revisions('second')), returncode=1))
        self.assertIsNone(idle.candidate(self.store))
        generation = idle.reset_worklist(self.store)
        self.assertEqual(self.worklist.read_bytes(), original)
        status = WorklistState('first').read()
        failed = self.store.get('failed')
        if not isinstance(status, dict) or not isinstance(failed, dict):
            raise AssertionError('expected persisted worklist status and failed run')
        self.assertEqual(status['status'], 'success')
        self.assertEqual(failed['phase'], 'error')
        self.assertEqual(require_candidate(self.store)['task'], 'first')
        self.assertEqual(WorklistState.revisions('first')['reset_generation']['generation'], generation)
        self.save_success('first')
        self.assertEqual(require_candidate(self.store)['task'], 'second')
        self.save_success('second')
        self.assertIsNone(idle.candidate(self.store))
        self.assertNotEqual(idle.reset_worklist(self.store), generation)
        self.assertEqual(require_candidate(self.store)['task'], 'first')

    def test_reset_worklist_refuses_active_and_missing_schedules(self):
        idle.dispatch(self.options, self.store)
        with self.assertRaisesRegex(RuntimeError, 'active'):
            idle.reset_worklist(self.store)
        run = self.store.owned(idle_queue.OWNER)[0]
        run['phase'] = 'complete'
        self.store.put(run)
        with WorklistState('first').lock():
            with self.assertRaisesRegex(RuntimeError, 'active'):
                idle.reset_worklist(self.store)
        with patch.object(ScheduleConfig, 'find_path', return_value=None):
            with self.assertRaisesRegex(ValueError, 'missing'):
                idle.reset_worklist(self.store)
        self.assertFalse((self.root / 'schedule_worklist' / 'reset.json').exists())

    def test_standalone_autofix_request_keeps_worklist_and_other_revisions(self):
        original = self.worklist.read_bytes()
        first = WorklistState.revisions('first')
        self.assertNotIn('original', idle.worklist_schedules(self.store)[1])
        state = WorklistState('original')
        state.request_training('original-001', allow_unlisted=True)
        revision = state.revisions('original')
        state.request_training('original-001', allow_unlisted=True)
        self.assertEqual(state.revisions('original'), revision)
        self.assertEqual(self.worklist.read_bytes(), original)
        self.assertEqual(WorklistState.revisions('first'), first)
        candidate = idle.candidate(self.store)
        assert candidate is not None
        self.assertEqual(candidate['task'], 'original')
        self.save_success('original')
        candidate = idle.candidate(self.store)
        assert candidate is not None
        self.assertNotEqual(candidate['task'], 'original')

    def test_targeted_training_request_is_prioritized_and_idempotent(self):
        original_worklist = self.worklist.read_bytes()
        original_first = WorklistState.revisions('first')
        self.save_success('second')
        # A failure under the old data/config revision must not suppress repair training.
        self.store.put(dict(id='old-failure', owner=idle_queue.OWNER, task='second', phase='error',
                            version=version(WorklistState.revisions('second')), returncode=1))
        state = WorklistState('second')
        state.request_training('repair-001')
        requested = WorklistState.revisions('second')
        state.request_training('repair-001')
        self.assertEqual(WorklistState.revisions('second'), requested)
        self.assertEqual(WorklistState.revisions('first'), original_first)
        self.assertEqual(self.worklist.read_bytes(), original_worklist)
        self.assertEqual(idle.dispatch(self.options, self.store)['queued'], 'second')
        self.assertIn('idle_worklist', idle.dispatch(self.options, self.store))
        run = next(run for run in self.store.owned(idle_queue.OWNER) if run['phase'] == 'queued')
        run['phase'] = 'complete'
        self.store.put(run)
        self.save_success('second')
        state.request_training('repair-001')
        self.assertEqual(require_candidate(self.store)['task'], 'first')

    def test_training_request_waits_for_idle_and_requires_worklist_membership(self):
        with self.assertRaisesRegex(ValueError, 'not in the training worklist'):
            WorklistState('absent').request_training('repair-001')
        WorklistState('second').request_training('repair-001')
        with patch.object(idle, 'idle_reason', return_value='autofix maintenance pending'):
            self.assertEqual(idle.dispatch(self.options, self.store)['idle_worklist'], 'autofix maintenance pending')
        self.assertEqual(self.store.owned(idle_queue.OWNER), [])
        self.assertEqual(idle.dispatch(self.options, self.store)['queued'], 'second')

    def test_failure_suppression_reset_and_configuration_change(self):
        idle.dispatch(self.options, self.store)
        request = self.store.owned(idle_queue.OWNER)[0]
        with self.assertRaisesRegex(RuntimeError, 'active'):
            idle.reset('first', self.store)
        request['phase'] = 'error'
        self.store.put(request)
        self.assertEqual(require_candidate(self.store)['task'], 'second')
        idle.reset('first', self.store)
        self.assertEqual(require_candidate(self.store)['task'], 'first')
        request['retry_allowed'] = False
        self.store.put(request)
        self.schedule.write_text('model.module: gru\n# changed\n')
        self.assertEqual(require_candidate(self.store)['task'], 'first')

    def test_missing_audit_directory_does_not_retrain_completed(self):
        self.save_success()
        self.assertEqual(require_candidate(self.store)['task'], 'second')
        self.folder.rmdir()
        self.assertEqual(require_candidate(self.store)['task'], 'second')

    def test_manual_schedule_lock_defers_only_that_schedule(self):
        with WorklistState('first').lock():
            self.assertEqual(require_candidate(self.store)['task'], 'second')

    def test_worker_rechecks_queue_version_and_disabled_setting(self):
        for disabled in (False, True):
            with self.subTest(disabled=disabled):
                idle.dispatch(self.options, self.store)
                options = dict(self.options, enabled=not disabled)
                if not disabled:
                    self.schedule.write_text(self.schedule.read_text() + '# edit\n')
                with patch.object(idle_queue, 'settings', return_value=options), patch.object(idle, '_launch') as launch:
                    self.assertEqual(idle.worker(), 0)
                    launch.assert_not_called()
                self.assertTrue(all(run['phase'] == 'deferred' for run in self.store.owned(idle_queue.OWNER)))

    def test_worker_launches_exactly_one_and_does_not_chain(self):
        idle.dispatch(self.options, self.store)
        with patch.object(idle_queue, 'settings', return_value=self.options), patch.object(idle, '_launch', return_value=0) as launch:
            self.assertEqual(idle.worker(), 0)
            launch.assert_called_once()
            self.assertEqual(launch.call_args.args[0]['task'], 'first')
            self.assertEqual(len(self.store.owned(idle_queue.OWNER)), 1)

    def test_model_discovery_leaves_queue_free_for_new_idle_work(self):
        from src.ops.scheduling import model_update_work, training_maintenance, training_scheduler

        def discover(store, mode):
            with idle_queue.queue_lock():
                idle._queue({'task': 'first', 'version': 'superseded'}, store, self.options)
            return {'task': 'slow-model', 'task_kind': model_update_work.TASK,
                    'version': 'model-gap', 'training_priority': 'non_production'}

        with (patch.object(training_scheduler, 'policy', return_value=('unified', False)),
              patch.object(training_maintenance, 'maintenance_request', return_value=None),
              patch.object(idle_queue, 'settings', return_value=self.options),
              patch.object(idle, 'worklist_schedules', return_value=({}, {}, [])),
              patch.object(model_update_work, 'enabled', return_value=True),
              patch.object(model_update_work, 'candidate', side_effect=discover) as scan,
              patch.object(idle, '_launch') as launch):
            idle.dispatch(self.options, self.store)
            scan.assert_not_called()
            idle.worker()
            scan.assert_called_once()
            launch.assert_not_called()
        self.assertEqual([run['task'] for run in self.store.owned(idle_queue.OWNER)], ['first'])

    def test_worker_priority_refusal_does_not_claim_starting(self):
        from src.ops.scheduling.maintenance_gate import MaintenanceBusy
        idle.dispatch(self.options, self.store)
        with patch.object(idle_queue, 'settings', return_value=self.options), patch.object(idle, '_launch') as launch, \
             patch('src.ops.scheduling.maintenance_gate.permit', side_effect=MaintenanceBusy('autofix waiting: repair')):
            self.assertEqual(idle.worker(), 0)
            launch.assert_not_called()
        request = self.store.owned(idle_queue.OWNER)[0]
        self.assertEqual(request['phase'], 'queued')
        self.assertIn('repair', request['blocked_by'])
        self.assertEqual(self.store.active(), [])

    def test_launch_registration_gate_and_start_mail_retry(self):
        idle.dispatch(self.options, self.store)
        request = self.store.owned(idle_queue.OWNER)[0]
        popen = subprocess.Popen
        def probe(command, **kwargs):
            if command[0] == 'git':
                return popen(command, **kwargs)
            # A real process can produce output only after its identity is durable.
            code = ('import os; fd=int(os.environ["LEARNDL_GATE_FD"]); '
                    'assert os.read(fd,1)==b"1"; os.close(fd); print("fit done", flush=True)')
            return popen([sys.executable, '-u', '-c', code], **kwargs)
        with idle.patch_admission.business_lease(self.root) as fd, patch.object(idle.subprocess, 'Popen', side_effect=probe):
            self.assertEqual(idle._launch(request, self.store, fd), 0)
        runtime.inspect_timeouts(self.store)
        self.assertEqual(self.store.get(request['id'])['phase'], 'complete')
        self.assertEqual(self.store.get(request['id'])['launch'], request['launch'])
        self.assertIn('fit done', Path(request['log_path']).read_text())
        with patch('src.ops.tasks.task.TaskDatabase'):
            send = Mock(return_value=False)
            self.assertFalse(run_notifications.deliver_timeout_events(send, self.store))
            send.return_value = True
            self.assertTrue(run_notifications.deliver_timeout_events(send, self.store))
            self.assertEqual(send.call_count, 2)  # Only start; success is mailed by the script.
            runtime.inspect_timeouts(self.store)
            run_notifications.deliver_timeout_events(send, self.store)
            self.assertEqual(send.call_count, 2)

    def test_training_child_keeps_patch_out_after_worker_exits(self):
        idle.dispatch(self.options, self.store)
        request = self.store.owned(idle_queue.OWNER)[0]
        popen = subprocess.Popen
        children = []

        def start_child(command, **kwargs):
            if command[0] == 'git':
                return popen(command, **kwargs)
            with self.assertRaises(idle.patch_admission.CodeBusy), idle.patch_admission.code_lease(self.root):
                self.fail('Patch entered during training startup')
            kwargs['stdin'] = subprocess.PIPE
            child = popen([sys.executable, '-c', 'import sys; sys.stdin.buffer.read()'], **kwargs)
            children.append(child)
            # Simulate loss of the supervisor after the training process is registered.
            return Mock(pid=child.pid, wait=Mock(side_effect=SystemExit))

        try:
            with (patch.object(idle, 'candidate', return_value=request),
                  patch.object(idle_queue, 'settings', return_value=self.options),
                  patch('src.ops.scheduling.maintenance_gate.permit', return_value=nullcontext()),
                  patch.object(idle.subprocess, 'Popen', side_effect=start_child),
                  self.assertRaises(SystemExit)):
                idle.worker()
            self.assertEqual(len(children), 1)
            self.assertIsNone(children[0].poll())
            with (patch('src.ops.scheduling.config.runtime_dir', return_value=self.root),
                  patch('src.ops.scheduling.maintenance_gate.permit', return_value=nullcontext()),
                  patch('src.ops.scheduling.maintenance_activity.training_blocker') as probe):
                for args in (['apply'], ['retry', '0.7.2/001']):
                    with self.subTest(args=args), patch.object(sys, 'argv', ['version_patch', *args]):
                        self.assertEqual(version_patch.main(), 1)
                probe.assert_not_called()  # The physical lock refused both before any patch preflight.
        finally:
            for child in children:
                child.communicate(timeout=10)
        with idle.patch_admission.code_lease(self.root):
            self.assertEqual(children[0].returncode, 0)

    def test_script_mail_receipts_and_watchdog_fallback(self):
        from datetime import datetime
        from src.ops.tasks.autorun import AutoRunTask
        from src.proj.util.web.emailer import Email
        for status, delivered, code, expected in [
            ('Success', True, 0, False), ('Success', False, 0, False),
            ('Error', True, 1, False), ('Error', False, 1, True),
            ('Success', True, 1, True), ('Error', True, -9, True),
        ]:
            with self.subTest(status=status, delivered=delivered, code=code):
                run = dict(id=f'{status}-{delivered}-{code}', owner=idle_queue.OWNER, task='first',
                           phase='complete' if code == 0 else 'error', pid=os.getpid(), script_email_enabled=True,
                           returncode=code, started_at=10, timeout_seconds=None)
                self.store.put(run)
                task = SimpleNamespace(email=True, kwargs={}, execution_status=status, task_name='schedule',
                                       time_str='now', source='py', task_full_name='schedule',
                                       init_time=datetime.now(), end_time=datetime.now(), status=status,
                                       error_message='', exit_message='', exit_files=[])
                with patch.dict(os.environ, {'LEARNDL_MANAGED_RUN': run['id']}), \
                     patch.object(Email, 'send', return_value=delivered):
                    AutoRunTask.send_email(cast(AutoRunTask, task))
                self.assertEqual(runtime.idle_exit_needs_email(self.store, run), expected)
                runtime.finish_idle_event(self.store, run, 'exit')
                send = Mock(return_value=True)
                with patch('src.ops.tasks.task.TaskDatabase'):
                    run_notifications.deliver_timeout_events(send, self.store)
                    runtime.finish_idle_event(self.store, run, 'exit again')
                    run_notifications.deliver_timeout_events(send, self.store)
                self.assertEqual(send.call_count, int(expected))

    def test_smtp_exception_leaves_error_for_watchdog_and_timeout_bypasses_receipt(self):
        from src.ops.tasks.autorun import AutoRunTask
        from src.proj.util.web.emailer import Email
        from datetime import datetime
        run = dict(id='mail-failed', owner=idle_queue.OWNER, task='first', phase='error', pid=os.getpid(),
                   returncode=1, started_at=10, timeout_seconds=None)
        self.store.put(run)
        task = SimpleNamespace(email=True, kwargs={}, execution_status='Error', task_name='schedule',
                               time_str='now', source='py', task_full_name='schedule',
                               init_time=datetime.now(), end_time=datetime.now(), status='Error',
                               error_message='', exit_message='', exit_files=[])
        with patch.dict(os.environ, {'LEARNDL_MANAGED_RUN': run['id']}), \
             patch.object(Email, 'send', side_effect=OSError('SMTP unavailable')):
            with self.assertRaises(OSError):
                AutoRunTask.send_email(cast(AutoRunTask, task))
            self.assertTrue(runtime.idle_exit_needs_email(self.store, run))
            run_store.record_script_email(success=False)
        run.update(phase='killed', term_at=20)
        self.assertTrue(runtime.idle_exit_needs_email(self.store, run))
        self.store.put(run)
        with patch.dict(os.environ, {'LEARNDL_MANAGED_RUN': run['id']}), patch.object(Email, 'send') as send:
            AutoRunTask.send_email(cast(AutoRunTask, task))
            send.assert_not_called()

    def test_pending_new_success_and_reported_error_mails_are_suppressed(self):
        for phase, code in [('complete', 0), ('deferred', 75), ('error', 1)]:
            run = dict(id=phase, owner=idle_queue.OWNER, task='first', phase=phase, pid=os.getpid(), script_email_enabled=True,
                       returncode=code, started_at=10, timeout_seconds=None)
            self.store.put(run)
            self.store.event(run, 'finished', 'old pending event')
            if phase == 'error':
                with patch.dict(os.environ, {'LEARNDL_MANAGED_RUN': run['id']}):
                    run_store.record_script_email(success=False)
        with patch('src.ops.tasks.task.TaskDatabase'):
            send = Mock(return_value=True)
            self.assertTrue(run_notifications.deliver_timeout_events(send, self.store))
            send.assert_not_called()
        with self.store.connect() as connection:
            self.assertEqual(connection.execute('SELECT count(*) FROM events WHERE sent=-1').fetchone()[0], 3)

    def test_legacy_running_task_keeps_result_mail_and_delivery_retry(self):
        run = dict(id='legacy', owner=idle_queue.OWNER, task='first', phase='running', pid=100,
                   returncode=0, started_at=10, timeout_seconds=None)
        self.store.put(run)
        with patch.object(process_scope, 'members', return_value=[]), patch('src.ops.tasks.task.TaskDatabase'):
            runtime.inspect_timeouts(self.store, now=100)
            send = Mock(side_effect=[True, False, True])  # Start succeeds, result retries.
            self.assertFalse(run_notifications.deliver_timeout_events(send, self.store))
            self.assertTrue(run_notifications.deliver_timeout_events(send, self.store))
            runtime.inspect_timeouts(self.store, now=101)
            run_notifications.deliver_timeout_events(send, self.store)
            self.assertEqual(send.call_count, 3)
            self.assertIn('finished', send.call_args.args[0])
            self.assertEqual(send.call_args_list[1].args, send.call_args_list[2].args)
            self.assertEqual(send.call_args_list[1].kwargs['delivery_id'],
                             send.call_args_list[2].kwargs['delivery_id'])

    def test_legacy_result_mail_suppressed_only_when_script_already_sent(self):
        run = dict(id='legacy-receipt', owner=idle_queue.OWNER, task='first', phase='complete',
                   pid=os.getpid(), returncode=0, started_at=10, timeout_seconds=None)
        self.store.put(run)
        self.assertTrue(runtime.idle_exit_needs_email(self.store, run))
        with patch.dict(os.environ, {'LEARNDL_MANAGED_RUN': run['id']}):
            run_store.record_script_email(success=True)
        self.assertFalse(runtime.idle_exit_needs_email(self.store, run))

    def test_legacy_previously_suppressed_result_is_recovered_once(self):
        run = dict(id='legacy-suppressed', owner=idle_queue.OWNER, task='first', phase='complete',
                   returncode=0, started_at=10, timeout_seconds=None)
        self.store.put(run)
        self.store.event(run, 'finished', 'legacy result')
        with self.store.connect() as connection:
            connection.execute('UPDATE events SET sent=-1')
        with patch('src.ops.tasks.task.TaskDatabase'):
            send = Mock(return_value=True)
            for _ in range(2):
                runtime.inspect_timeouts(self.store, now=100)
                run_notifications.deliver_timeout_events(send, self.store)
            send.assert_called_once()

    def test_no_output_timeout_then_term_and_kill(self):
        output = self.root / 'output.log'
        output.write_text('progress\n')
        os.utime(output, (1000, 1000))
        run = dict(id='run', owner=idle_queue.OWNER, task='first', phase='running', started_at=10,
                   pid=100, uid=os.getuid(), process_created=10, timeout_seconds=None,
                   progress_timeout_seconds=43200, log_path=str(output), revisions={}, version='v')
        self.store.put(run)
        with patch.object(process_scope, 'members', return_value=[Mock()]), patch.object(process_scope, 'signal_members') as send:
            runtime.inspect_timeouts(self.store, now=44199)
            send.assert_not_called()
            runtime.inspect_timeouts(self.store, now=44200)
            self.assertEqual(send.call_args.args[-1], signal.SIGTERM)
            # Late output cannot cancel an already persisted termination intent.
            os.utime(output, (44201, 44201))
            runtime.inspect_timeouts(self.store, now=44230)
            self.assertEqual(send.call_args.args[-1], signal.SIGKILL)
        with patch.object(process_scope, 'members', return_value=[]), patch('src.ops.tasks.task.TaskDatabase'):
            runtime.inspect_timeouts(self.store, now=44231)
        self.assertEqual(self.store.get('run')['phase'], 'killed')

    def test_reboot_ignores_reused_pid_and_reports_abnormal_exit(self):
        run = dict(id='run', owner=idle_queue.OWNER, task='first', phase='running', started_at=10,
                   pid=os.getpid(), runner_pid=os.getpid(), boot_id='old-boot', timeout_seconds=None,
                   revisions={}, version='v')
        self.store.put(run)
        with patch.object(process_scope, 'boot_id', return_value='new-boot'):
            self.assertEqual(process_scope.members(run), [])
            runtime.inspect_timeouts(self.store, now=100)
        self.assertEqual(self.store.get('run')['phase'], 'error')
        with self.store.connect() as connection:
            self.assertEqual(connection.execute('SELECT count(*) FROM events').fetchone()[0], 2)


class FitOccupancyTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(patch.object(FitLock, 'LOCK_DIR', self.root))
        self.enterContext(patch.object(FitLockNN, 'LOCK_DIR', self.root))
        self.enterContext(patch.object(FitLockNN, 'enabled', return_value=True))

    def test_shared_fits_are_unlimited_and_nn_stays_exclusive(self):
        self.assertFalse(FitLock.is_held())
        with FitLock.guard(), FitLock.guard():
            self.assertTrue(FitLock.is_held())
            self.assertFalse(FitLockNN.is_held())
        with FitLockNN.guard():
            self.assertTrue(FitLock.is_held())  # Old running NN compatibility.
            with FitLockNN.lock_path().open('a') as stream:
                with self.assertRaises(portalocker.LockException):
                    portalocker.lock(stream, portalocker.LOCK_EX | portalocker.LOCK_NB)
        self.assertFalse(FitLock.is_held())
        with FitLockNN.guard(try_cuda=False):
            self.assertFalse(FitLockNN.is_held())

    def test_process_death_releases_shared_occupancy(self):
        code = ('import portalocker,sys,time; f=open(sys.argv[1],"a"); '
                'portalocker.lock(f,portalocker.LOCK_SH); print("ready",flush=True); time.sleep(60)')
        proc = subprocess.Popen([sys.executable, '-c', code, str(FitLock.lock_path())], stdout=subprocess.PIPE, text=True)
        stdout = proc.stdout
        if stdout is None:
            raise AssertionError('child stdout was not captured')
        try:
            self.assertEqual(stdout.readline().strip(), 'ready')
            with FitLock.guard():
                self.assertTrue(FitLock.is_held())
            proc.kill()
            proc.wait(timeout=5)
            self.assertFalse(FitLock.is_held())
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            stdout.close()

    def test_gpu_gate_counts_memory_and_fit_locks_only(self):
        with patch('src.proj.MACHINE', SimpleNamespace(cuda_server=True)), \
             patch.object(idle.sys, 'platform', 'linux'), patch.object(idle, 'gpu_memory_percent') as gpu:
            gpu.return_value = 19.99
            self.assertIsNone(idle.idle_reason({}))
            gpu.return_value = 20
            reason = idle.idle_reason({})
            assert reason is not None
            self.assertIn('busy', reason)
            with FitLock.guard():
                self.assertEqual(idle.idle_reason({}), 'fit lock occupied')
            gpu.side_effect = ValueError('no GPU')
            reason = idle.idle_reason({})
            assert reason is not None
            self.assertIn('unavailable', reason)

    def test_gpu_visible_uuid_and_unavailable_device(self):
        output = SimpleNamespace(stdout='0, GPU-a, 200, 1000\n1, GPU-b, 50, 1000\n')
        with patch.object(idle.subprocess, 'run', return_value=output), patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': 'GPU-b'}):
            self.assertEqual(idle.gpu_memory_percent(), 5)
        with patch.object(idle.subprocess, 'run', return_value=output), patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '-1'}):
            with self.assertRaises(ValueError):
                idle.gpu_memory_percent()

    def test_installer_creates_independent_unbounded_worker_unit(self):
        config = load_config(PATH.main / 'configs/automation', 'mengkjin-server')
        plan = build_plan(config, PATH.main, Path(sys.executable))
        worker = plan['units']['learndl-idle-worklist.service']
        validate_unit('learndl-idle-worklist.service', worker)
        self.assertNotIn('MemoryMax', worker)
        self.assertIn('TimeoutStartSec=infinity', worker)
        self.assertIn('MemoryMax=1G', plan['units']['learndl-watchdog.service'])
        self.assertEqual(config['watchdog']['jobs']['idle_worklist']['interval_seconds'], 120)


if __name__ == '__main__':
    unittest.main()
