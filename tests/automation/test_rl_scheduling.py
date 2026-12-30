"""Git-triggered RL attempts, using temporary repositories and no SMTP/GPU."""
from __future__ import annotations

__all__ = [
    'require_rl',
    'RLSchedulingTest',
]
import json
import os
from typing import Any, cast
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import portalocker
import yaml

from src.ops.scheduling import idle_queue, idle_worklist as idle, rl_experiment as rl, run_notifications, run_store, runtime
from src.ops.scheduling.config import resolve_entrypoint
from src.ops.scheduling.recovery import evidence, recovery_plan
from src.proj import PATH
from src.proj.util.script import FitLock, FitLockNN


def require_rl(store, **kwargs):
    """Observation used by tests that have just published a valid config."""
    observed = rl.observe(store, **kwargs)
    if not isinstance(observed, dict):
        raise AssertionError('expected an RL configuration')
    return observed


class RLSchedulingTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        # Real script wrappers change cwd to the mocked PATH.main. Restore it
        # before deleting that directory so later subprocess tests can start.
        self.addCleanup(os.chdir, Path.cwd())
        self.root = Path(temp.name)
        self.store = run_store.RunStore(self.root / 'state/runs.sqlite')
        self.enterContext(patch.object(rl, 'settings', return_value={'enabled': True, 'interval_seconds': 0}))
        self.enterContext(patch.object(PATH, 'main', self.root))
        self.enterContext(patch.object(idle_queue, 'runtime_dir', return_value=self.root / 'runtime'))
        self.enterContext(patch.object(idle, 'runtime_dir', return_value=self.root / 'runtime'))
        self.enterContext(patch.object(idle.patch_admission, 'admission_reason', return_value=None))
        self.enterContext(patch.object(rl, 'runtime_dir', return_value=self.root / 'runtime'))
        self.enterContext(patch.object(idle, 'idle_reason', return_value=None))
        self.git('init', '-q')
        self.git('config', 'user.email', 'test@example.invalid')
        self.git('config', 'user.name', 'Test')
        self.path = self.root / rl.CONFIG_PATH
        self.path.parent.mkdir(parents=True)
        self.doc: dict[str, Any] = dict(enabled=True, mode='single', rerun_mark='one', recipient=None, no_email=False,
                        single=dict(alpha='pred@test', start=20240101, end=20241231,
                                    snapshot_dir='snapshot', output_root=str(self.root / 'results'),
                                    training={'device': 'cpu', 'total_timesteps': 16}),
                        walk_forward=dict(panel='panel.npz', output='results/walk',
                                          screen={}, first_quarter='2023Q1', last_quarter='2023Q2'))
        self.commit()
        self.options = {'enabled': False}

    def git(self, *args):
        return subprocess.run(['git', '-C', str(self.root), *args], check=True,
                              capture_output=True, text=True).stdout.strip()

    def commit(self):
        self.path.write_text(yaml.safe_dump(self.doc))
        self.git('add', rl.CONFIG_PATH)
        self.git('commit', '-qm', 'config')

    def resume_request(self, name='resume-one'):
        import hashlib
        from src.ops.scheduling.rl_resume import submit
        run = self.root.resolve()/'results/custom/rl_experimental/old-run'
        run.mkdir(parents=True, exist_ok=True)
        for file in ('config.json', 'identity.json'):
            (run/file).write_text('{}')
        (run/'system.json').write_text(json.dumps({'git_revision': 'a'*40}))
        digest = hashlib.sha256(b'{}').hexdigest()
        plan = dict(run=str(run), source_commit='a'*40, config_sha256=digest,
                    identity_sha256=digest, recipient='resume@example.com')
        return submit(self.root, name, plan), plan

    def test_resume_shared_queue_survives_poll_and_is_consumed_once(self):
        from src.ops.scheduling.rl_resume import submit
        path, plan = self.resume_request()
        self.assertEqual(submit(self.root, 'resume-one', plan), path)
        with self.assertRaisesRegex(ValueError, 'immutable'):
            submit(self.root, 'resume-one', plan | {'recipient': 'other@example.com'})
        request = require_rl(self.store)
        self.assertEqual(request['resume_request_id'], 'resume-one')
        idle.dispatch(self.options, self.store)
        queued = [r for r in self.store.owned(idle_queue.OWNER) if r['phase'] == 'queued']
        self.assertEqual(len(queued), 1)
        idle.dispatch(self.options, self.store)
        self.assertEqual(self.store.get(queued[0]['id'])['phase'], 'queued')
        queued[0]['phase'] = 'error'
        self.store.put(queued[0])
        next_request = require_rl(run_store.RunStore(self.store.path))
        self.assertNotIn('resume_request_id', next_request)
        self.resume_request('resume-two')
        self.assertEqual(require_rl(self.store)['resume_request_id'], 'resume-two')

    def test_resume_execution_keeps_original_output_and_uses_fit_guard(self):
        from src.ops.scheduling.rl_resume import recheck
        path, plan = self.resume_request()
        request = require_rl(self.store) | dict(id='resume-job', owner=idle_queue.OWNER, phase='running')
        self.store.put(request)
        with patch.object(rl, 'fit_guard', side_effect=portalocker.LockException('busy')):
            self.assertEqual(rl.execute(request, self.store), 75)
        called = []

        def main(**kwargs):
            called.append(kwargs)
            self.assertEqual(len(sys.argv), 1)
            return SimpleNamespace(success=True, execution_success=True)

        with patch.object(rl, 'fit_guard'), \
             patch('src.shared.dynamic_import.dynamic_modules', return_value=[SimpleNamespace(main=main)]):
            self.assertEqual(rl.execute(request, self.store), 0)
        self.assertEqual(called[0]['request_path'], str(path))
        self.assertEqual(evidence(self.store, request['id'])['output_directory'], plan['run'])
        (Path(plan['run'])/'config.json').write_text('{"changed":true}')
        with self.assertRaisesRegex(ValueError, 'changed'):
            recheck(request, self.root)

    def test_committed_top50_is_observed_once_across_restarts(self):
        self.doc.update(mode='top50_supervised', top50_supervised={
            'kind': 'top50_supervised', 'output_root': 'results/custom/test', 'alpha': 'pred@test',
            'train': [20170104, 20201230], 'valid': [20210104, 20221229], 'development': [20230103, 20251230]})
        self.commit()
        request = require_rl(self.store)
        self.assertEqual(request['config']['experiment']['kind'], 'top50_supervised')
        self.store.put(request | dict(id='top50', owner=idle_queue.OWNER, phase='complete', returncode=0))
        restarted = run_store.RunStore(self.store.path)
        self.assertIsNone(rl.observe(restarted))
        self.assertEqual(rl.status(restarted)['status'], 'complete')
        self.assertIsNone(rl.status(restarted).get('error'))

    def test_both_formats_and_invalid_values(self):
        self.assertEqual(rl.read_config(self.path)['mode'], 'single')
        self.doc['mode'] = 'walk_forward'
        self.assertEqual(rl.parse_config(yaml.safe_dump(self.doc))['experiment']['kind'], 'walk_forward')
        old = rl.parse_config(json.dumps(self.doc['single']), yaml_format=False)
        self.assertEqual(old['experiment']['alpha'], 'pred@test')
        for update in ({'mode': 'bad'}, {'no_email': 'false'}, {'rerun_mark': []}, {'extra': 1}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                rl.parse_config(yaml.safe_dump(self.doc | update))
        with self.assertRaises(ValueError):
            rl.parse_config('mode: single\nmode: single')
        top50 = dict(alpha='pred@test', output_root='results/top50', train=[20170104, 20201230],
                     valid=[20210104, 20221229], development=[20230103, 20251230], full_development='false')
        with self.assertRaisesRegex(ValueError, 'full_development'):
            rl.parse_config(yaml.safe_dump(self.doc | dict(mode='top50_supervised', top50_supervised=top50)))

    def test_git_identity_rerun_revert_and_unrelated_commit(self):
        first = require_rl(self.store)
        (self.root / 'unrelated').write_text('new')
        self.git('add', 'unrelated')
        self.git('commit', '-qm', 'unrelated')
        self.assertEqual(require_rl(self.store)['version'], first['version'])
        self.doc['rerun_mark'] = 'two'
        self.commit()
        second = require_rl(self.store)
        self.assertNotEqual(second['version'], first['version'])
        self.doc['rerun_mark'] = 'one'
        self.commit()
        self.assertNotEqual(require_rl(self.store)['version'], first['version'])
        self.path.write_text(self.path.read_text() + '# local edit\n')
        self.assertIsNone(rl.observe(self.store))
        self.assertIn('local/uncommitted', rl.status(self.store)['error'])

    def test_failure_and_success_never_retry_after_restart(self):
        for phase in ('error', 'complete', 'killed'):
            request = require_rl(self.store)
            request.update(id=phase, phase=phase, owner=idle_queue.OWNER)
            self.store.put(request)
            self.assertIsNone(rl.observe(run_store.RunStore(self.store.path)))
            self.assertFalse(recovery_plan(self.store, request, {})['retry'])
            self.doc['rerun_mark'] = phase
            self.commit()
            self.assertIsNotNone(rl.observe(self.store))

    def test_latest_queue_disabled_and_removed(self):
        idle.dispatch(self.options, self.store)
        first = self.store.owned(idle_queue.OWNER)[0]
        self.doc['rerun_mark'] = 'new'
        self.commit()
        idle.dispatch(self.options, self.store)
        rows = self.store.owned(idle_queue.OWNER)
        self.assertEqual(self.store.get(first['id'])['phase'], 'deferred')
        self.assertEqual(sum(r['phase'] == 'queued' for r in rows), 1)
        self.doc['enabled'] = False
        self.commit()
        idle.dispatch(self.options, self.store)
        self.assertFalse(any(r['phase'] == 'queued' for r in self.store.owned(idle_queue.OWNER)))
        self.path.unlink()
        self.assertIsNone(rl.observe(self.store))

    def test_busy_wait_and_same_version_only_one_queue(self):
        with patch.object(idle, 'idle_reason', return_value='GPU busy'):
            idle.dispatch(self.options, self.store)
            self.assertEqual(rl.status(self.store)['wait_reason'], 'GPU busy')
            self.assertEqual(self.store.owned(idle_queue.OWNER), [])
        idle.dispatch(self.options, self.store)
        idle.dispatch(self.options, self.store)
        self.assertEqual(len(self.store.owned(idle_queue.OWNER)), 1)

    def test_observation_interval_does_not_weaken_worker_recheck(self):
        first = require_rl(self.store)
        self.doc['rerun_mark'] = 'later'
        self.commit()
        with patch.object(rl, 'settings', return_value={'enabled': True, 'interval_seconds': 120}):
            self.assertEqual(require_rl(self.store, throttle=True)['version'], first['version'])
            self.assertNotEqual(require_rl(self.store)['version'], first['version'])

    def test_eligible_worklist_precedes_rl_and_rl_precedes_non_production(self):
        from src.ops.scheduling import training_scheduler

        with patch.object(idle, 'worklist_schedules', return_value=({}, {'model': {}}, [])), \
             patch.object(idle, '_candidate', return_value={'task': 'model', 'version': 'm'}) as model, \
             patch.object(training_scheduler, 'policy', return_value=('unified', False)):
            idle.dispatch({'enabled': True}, self.store)
            queued = self.store.owned(idle_queue.OWNER)[-1]
            self.assertEqual(queued['task'], 'model')
            self.store.put(queued | {'phase': 'complete'})
            model.return_value = None
            idle._dispatch({'enabled': True}, self.store, non_production={
                'task': 'update', 'version': 'u', 'training_priority': 'non_production'})
            self.assertEqual(self.store.owned(idle_queue.OWNER)[-1]['task_kind'], rl.TASK)

    def test_worklist_is_visible_while_rl_holds_the_channel(self):
        from src.ops.scheduling import training_scheduler

        running = require_rl(self.store) | dict(id='active-rl', owner=idle_queue.OWNER, phase='running', queued_at=2, started_at=3)
        self.store.put(running)
        with patch.object(idle, 'worklist_schedules', return_value=({}, {'model': {}}, [])), \
             patch.object(idle, '_candidate', return_value={'task': 'model', 'version': 'm'}), \
             patch.object(idle, 'members', return_value=[]), \
             patch.object(training_scheduler, 'policy', return_value=('unified', False)), \
             patch.object(idle, '_promotion_resources_ready', return_value=False):
            idle.dispatch({'enabled': True}, self.store)
        self.assertEqual(self.store.owned(idle_queue.OWNER)[-1]['task'], 'model')

    def test_pause_uses_original_run_and_is_not_a_fresh_git_request(self):
        from src.ops.scheduling.recovery import record

        first = require_rl(self.store) | dict(id='paused-rl', owner=idle_queue.OWNER, phase='deferred', queued_at=1, started_at=2)
        self.store.put(first)
        record(self.store, 'paused-rl', script_outcome='maintenance_paused', checkpoint_config_sha256='a'*64)
        self.assertIsNone(rl.observe(self.store))
        resumed = rl.paused_candidate(self.store)
        if resumed is None:
            self.fail('Expected a durable RL continuation')
        self.assertEqual(resumed['rl_logical_id'], first['id'])
        self.assertEqual(resumed['rl_paused_parent'], first['id'])
        self.assertEqual(resumed['config'], first['config'])
        from src.ops.scheduling import training_scheduler
        for mode in ('legacy', 'observe', 'unified'):
            with self.subTest(mode=mode), patch.object(training_scheduler, 'policy', return_value=(mode, False)):
                idle.dispatch(self.options, self.store)
                queued = self.store.owned(idle_queue.OWNER)[-1]
                self.assertEqual(queued['rl_paused_parent'], first['id'])
                self.store.put(queued | {'phase': 'deferred'})
        self.store.put(resumed | dict(id='resumed-rl', owner=idle_queue.OWNER, phase='complete', queued_at=3, started_at=4))
        self.assertIsNone(rl.paused_candidate(self.store))

    def test_mail_single_result_suppression_and_no_email(self):
        request = require_rl(self.store) | dict(id='run', owner=idle_queue.OWNER, phase='complete',
                                               returncode=0, started_at=1, timeout_seconds=None)
        self.store.put(request)
        self.assertFalse(runtime.idle_exit_needs_email(self.store, request))
        with self.store.connect() as db:
            db.execute('INSERT INTO script_mail VALUES (?,?,?)', ('run', 'success', 1))
        self.assertFalse(runtime.idle_exit_needs_email(self.store, request))
        request.update(no_email=True, returncode=-9)
        self.assertFalse(runtime.idle_exit_needs_email(self.store, request))
        self.store.event(request, 'started', 'start')
        sender = Mock(return_value=True)
        run_notifications.deliver_timeout_events(sender, self.store)
        sender.assert_not_called()

    def test_fit_guard_nonblocking_and_released(self):
        with patch.object(FitLock, 'LOCK_DIR', self.root), patch.object(FitLockNN, 'LOCK_DIR', self.root):
            with rl.fit_guard():
                self.assertTrue(FitLock.is_held())
                with self.assertRaises(portalocker.LockException):
                    with rl.fit_guard():
                        pass
            self.assertFalse(FitLock.is_held())

    def test_execute_snapshot_and_result_failure(self):
        request = require_rl(self.store) | dict(id='run', owner=idle_queue.OWNER, phase='running')
        self.store.put(request)
        main = Mock(return_value=SimpleNamespace(success=True, execution_success=False))
        with patch.object(rl, 'fit_guard'), \
             patch('src.shared.python_script.as_script_main'), \
             patch('src.shared.dynamic_import.dynamic_modules',
                   return_value=[SimpleNamespace(main=main)]):
            self.assertEqual(rl.execute(request, self.store), 1)
        path = Path(main.call_args.kwargs['config_path'])
        config = json.loads(path.read_text())
        self.assertTrue(config['output_root'].endswith('automatic/run'))
        self.assertEqual(config['scheduling_provenance']['version'], request['version'])
        self.assertEqual(evidence(self.store, 'run')['script_outcome'], 'error')
        self.assertTrue((path.parent / 'rl_experiment.yaml').is_file())

    def test_changed_version_and_lock_contention_defer_before_training(self):
        request = require_rl(self.store) | dict(id='run', owner=idle_queue.OWNER, phase='running')
        with patch.object(rl, 'fit_guard', side_effect=portalocker.LockException):
            self.assertEqual(rl.execute(request, self.store), 75)
        self.doc['rerun_mark'] = 'changed'
        self.commit()
        with patch.object(rl, 'fit_guard'), patch('src.shared.dynamic_import.dynamic_modules') as load:
            self.assertEqual(rl.execute(request, self.store), 75)
            load.assert_not_called()

    def test_worker_arguments_are_isolated_through_import_and_call(self):
        from src.ops.tasks.recorder import BackendTaskRecorder
        request = require_rl(self.store) | dict(id='argv-test', owner=idle_queue.OWNER, phase='running')
        self.store.put(request)
        worker_args = ['idle_worklist.py', '_child', request['id']]
        script = resolve_entrypoint('train_rl_experiment')
        for fail in (False, True):
            with self.subTest(fail=fail):
                def main(**kwargs):
                    parsed = BackendTaskRecorder.parse_kwargs(kwargs)
                    self.assertEqual(sys.argv, [str(script)])
                    self.assertEqual(parsed['config_path'], kwargs['config_path'])
                    self.assertEqual(parsed['no_email'], request['no_email'])
                    if fail:
                        raise RuntimeError('experiment failed')
                    return SimpleNamespace(success=True, execution_success=True)

                def load(path):
                    self.assertEqual(path, script)
                    BackendTaskRecorder.parse_kwargs({})  # Also safe during script import.
                    return [SimpleNamespace(main=main)]

                with patch.object(sys, 'argv', worker_args), patch.object(rl, 'fit_guard'), \
                     patch('src.shared.dynamic_import.dynamic_modules', side_effect=load):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, 'experiment failed'):
                            rl.execute(request, self.store)
                    else:
                        self.assertEqual(rl.execute(request, self.store), 0)
                    self.assertIs(sys.argv, worker_args)

    def test_running_version_finishes_before_latest_is_queued(self):
        request = require_rl(self.store) | dict(id='run', owner=idle_queue.OWNER, phase='running', started_at=1)
        self.store.put(request)
        self.doc['rerun_mark'] = 'newer'
        self.commit()
        idle.dispatch(self.options, self.store)
        self.assertEqual(len(self.store.owned(idle_queue.OWNER)), 1)
        self.assertEqual(self.store.get('run')['version'], request['version'])
        request['phase'] = 'complete'
        self.store.put(request)
        idle.dispatch(self.options, self.store)
        self.assertNotEqual(self.store.owned(idle_queue.OWNER)[-1]['version'], request['version'])

    def test_git_timeouts_wait_without_configuration_email_and_recover(self):
        run = subprocess.run
        for command in ('status', 'rev-parse', 'show', 'log'):
            def probe(argv, **kwargs):
                if command in argv:
                    raise subprocess.TimeoutExpired(argv, 10)
                return run(argv, **kwargs)
            with self.subTest(command=command), patch.object(rl.subprocess, 'run', side_effect=probe):
                self.assertIsNone(rl.observe(self.store))
                self.assertEqual(rl.status(self.store)['status'], 'waiting for git')
                self.assertNotIn('_revision', rl.status(self.store))
                with self.store.connect() as db:
                    self.assertEqual(db.execute('SELECT COUNT(*) FROM events').fetchone()[0], 0)
            self.assertIsInstance(require_rl(self.store), dict)

    def test_git_timeout_backoff_and_worker_recheck(self):
        with patch.object(rl, 'settings', return_value={'enabled': True, 'interval_seconds': 120}):
            with patch.object(rl, 'git_revision', side_effect=rl.GitProbeUnavailable('timeout')) as probe:
                self.assertIsNone(rl.observe(self.store, throttle=True))
                self.assertIsNone(rl.observe(run_store.RunStore(self.store.path), throttle=True))
                probe.assert_called_once()
            self.assertIsInstance(require_rl(self.store), dict)  # Fresh worker does not use the backoff cache.

    def test_git_timeout_defers_stale_rl_queue_but_allows_model_worklist(self):
        idle.dispatch(self.options, self.store)
        queued = self.store.owned(idle_queue.OWNER)[0]
        model = dict(task='model', version='model-v1')
        with patch.object(rl, 'git_revision', side_effect=rl.GitProbeUnavailable('timeout')), \
             patch.object(idle, 'worklist_schedules', return_value=({}, {'model': {}}, [])), \
             patch.object(idle, '_candidate', return_value=model), \
             patch('src.ops.scheduling.factor_sequence.observe', return_value=None):
            result = idle.dispatch({'enabled': True}, self.store)
        self.assertEqual(result['queued'], 'model')
        self.assertEqual(self.store.get(queued['id'])['phase'], 'deferred')

    def test_invalid_config_notification_deduplicated(self):
        self.doc['mode'] = 'invalid'
        self.commit()
        self.assertIsNone(rl.observe(self.store))
        self.assertIsNone(rl.observe(self.store))
        with self.store.connect() as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM events').fetchone()[0], 1)
        self.assertEqual(self.store.owned(idle_queue.OWNER), [])

    def test_invalid_config_notification_recipient_and_opt_out(self):
        self.doc.update(mode='invalid', recipient='research@example.invalid')
        self.commit()
        rl.observe(self.store)
        sender = Mock(return_value=True)
        run_notifications.deliver_timeout_events(sender, self.store)
        self.assertEqual(sender.call_args.kwargs['recipient'], 'research@example.invalid')
        self.doc['no_email'] = True
        self.commit()
        rl.observe(self.store)
        sender.reset_mock()
        run_notifications.deliver_timeout_events(sender, self.store)
        sender.assert_not_called()

    def test_shared_worker_installed_when_only_rl_is_enabled(self):
        from src.ops.scheduling.config import load_config
        from src.ops.scheduling.installer import build_plan, validate_unit
        # The committed installer documents, not the temporary Git fixture.
        root = Path(__file__).resolve().parents[2]
        config = load_config(root / 'configs/automation', 'mengkjin-server')
        config['watchdog']['jobs']['idle_worklist']['enabled'] = False
        (self.root / 'scripts').symlink_to(root / 'scripts', target_is_directory=True)
        plan = build_plan(config, root=self.root, python=Path(sys.executable))
        self.assertIn('learndl-idle-worklist.service', plan['units'])
        validate_unit('learndl-idle-worklist.service', plan['units']['learndl-idle-worklist.service'])

    def test_worker_rechecks_configuration_and_does_not_launch_twice(self):
        idle.dispatch(self.options, self.store)
        request = self.store.owned(idle_queue.OWNER)[-1]
        with patch.object(idle, 'RunStore', return_value=self.store), \
             patch.object(idle_queue, 'settings', return_value=self.options), \
             patch.object(idle, '_launch', return_value=0) as launch:
            self.assertEqual(idle.worker(), 0)
            self.assertEqual(idle.worker(), 0)
            launch.assert_called_once()
        self.assertEqual(self.store.get(request['id'])['phase'], 'starting')

    def test_cpu_script_pipeline_and_bundle_attachment_callback(self):
        """Actual PPO/report/bundle, synthetic input, isolated task and mail."""
        import inspect
        from src.ops.tasks.autorun import AutoRunTask
        from src.proj import Proj
        from src.shared.python_script import as_script_main
        from src.shared.dynamic_import import dynamic_modules
        from src.res.experimental.rl.data import make_synthetic_panel
        from src.res.experimental.rl import experiment
        script = resolve_entrypoint('train_rl_experiment')
        snapshot = self.root / 'snapshot'
        snapshot.mkdir()
        for name in ('manifest.json', 'quality_report.json'):
            (snapshot / name).write_text('{}')
        self.doc['single']['training'].update(candidate_count=8, max_holdings=4, max_weight=.3,
                                              n_envs=1, rollout_steps=8, batch_size=8,
                                              update_epochs=1, hidden_dim=16, total_timesteps=16)
        self.commit()
        request = require_rl(self.store) | dict(id='cpu-smoke', owner=idle_queue.OWNER, phase='running')
        self.store.put(request)
        with as_script_main(script):
            module = next(iter(dynamic_modules(script)))
        original = inspect.unwrap(module.main)
        fake_task = SimpleNamespace(kwargs={}, email=True)

        def call(**kwargs):
            result = original(config_path=kwargs['config_path'], recipient=kwargs['recipient'],
                              no_email=kwargs['no_email'])
            return SimpleNamespace(success=result['status'] == 'success', execution_success=True)

        with patch.object(rl, 'fit_guard'), \
             patch('src.shared.dynamic_import.dynamic_modules', return_value=[SimpleNamespace(main=call)]), \
             patch.object(AutoRunTask, 'current', return_value=fake_task), \
             patch.object(Proj, 'email_attachments', []), \
             patch.object(experiment, '_snapshot', return_value=(make_synthetic_panel(70, 24, 4, seed=5), snapshot)):
            self.assertEqual(rl.execute(request, self.store), 0)
            attachments = list(cast(Any, Proj.email_attachments))
        self.assertTrue(any(str(p).endswith('.json') for p in attachments))
        self.assertTrue(any(str(p).endswith('.zip') for p in attachments))
        result_root = self.root / 'results/automatic/cpu-smoke'
        run = next((result_root / 'runs').iterdir())
        metrics = json.loads((run / 'metrics.json').read_text())
        self.assertEqual(metrics['completed_updates'], 2)
        saved = json.loads((run / 'experiment_config.json').read_text())
        self.assertEqual(saved['scheduling_provenance']['version'], request['version'])
