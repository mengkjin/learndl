"""Exercise maintenance state and fit boundaries with a temporary scheduler ledger."""
from contextlib import nullcontext
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import json
import os
import subprocess
import sys
import time

from src.ops.scheduling import idle_queue, idle_worklist, training_maintenance as maintenance, training_resume
from src.ops.scheduling.run_store import RunStore
from src.ops.scheduling.runtime import idle_exit_needs_email
from src.proj.util.script.fit_lock import FitLock, FitLockNN


class TrainingMaintenanceTest(TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.root = Path(temp)
        self.store = RunStore(self.root / 'runs.sqlite')
        self.enterContext(patch.object(maintenance, 'runtime_dir', return_value=self.root))
        self.enterContext(patch.object(idle_queue, 'runtime_dir', return_value=self.root))
        self.enterContext(patch.object(idle_worklist, 'runtime_dir', return_value=self.root))
        self.enterContext(patch.object(maintenance, 'installed_config', return_value={}))
        self.enterContext(patch.object(FitLock, 'LOCK_DIR', self.root))
        self.installation = self.enterContext(patch(
            'src.ops.scheduling.install_request.current', return_value={}))
        self.enterContext(patch.dict(os.environ, {'LEARNDL_MANAGED_RUN': '', 'LEARNDL_AUTOFIX_ID': ''}))

    def test_paused_training_reopens_the_renumbered_entrypoint(self):
        from src.ops.scheduling.config import resolve_entrypoint
        from src.ops.scheduling.worklist_execution import ScheduleWorklist

        scripts = self.root / 'scripts/4_train'
        scripts.mkdir(parents=True)
        tickets = self.root / 'maintenance-resumes'
        tickets.mkdir()
        self.enterContext(patch('src.ops.paths.ROOT', self.root))
        self.enterContext(patch('src.ops.scheduling.worklist_execution.resolve_entrypoint',
                                side_effect=lambda name: resolve_entrypoint(name, self.root)))
        self.enterContext(patch.object(sys, 'argv', []))
        for kind, name in [('model', 'train_model'), ('schedule', 'schedule_model')]:
            with self.subTest(kind=kind):
                old = scripts / f'2_{name}.py'
                old.write_text("from pathlib import Path\nfrom types import SimpleNamespace\n"
                               "def main(**kwargs):\n"
                               "    Path(__file__).with_suffix('.called').write_text(str(kwargs))\n"
                               "    return SimpleNamespace(success=True, execution_success=True)\n")
                if kind == 'schedule':
                    self.assertEqual(ScheduleWorklist.SCHEDULE_SCRIPT, old)
                ticket = dict(entry=kind, worklist=None, email=False, short_test=False,
                              schedule_name='example', model_path=str(self.root / 'saved-model'))
                (tickets / f'{kind}.json').write_text(json.dumps(ticket))
                renamed = old.rename(scripts / f'093_{name}.py')
                training_resume.execute({'id': kind})
                self.assertEqual(sys.argv, [str(renamed)])
                options = renamed.with_suffix('.called').read_text()
                if kind == 'schedule':
                    self.assertEqual(ScheduleWorklist.SCHEDULE_SCRIPT, renamed)
                    self.assertEqual(ScheduleWorklist._load_schedule_main().__code__.co_filename, str(renamed))
                    self.assertIn(ticket['model_path'], options)

    def test_verified_request_and_scoped_authorized_install(self):
        self.assertIsNone(maintenance.maintenance_request('research'))
        maintenance.publish_request('git', 'new-head')
        request = maintenance.maintenance_request('research')
        assert request is not None
        self.assertEqual(request['id'], 'new-head')
        maintenance.publish_request('git')
        self.installation.return_value = {
            'id': 'install-1', 'phase': 'waiting', 'groups': ['manual'],
            'boot_id': 'boot', 'expires_at': time.time() + 60,
            'admission_plan': {'impact': {'mode': 'exclusive'}},
        }
        with patch('src.ops.scheduling.process_scope.boot_id', return_value='boot'):
            self.assertIsNone(maintenance.maintenance_request('research'))
            request = maintenance.maintenance_request('manual')
            assert request is not None
            self.assertEqual(request['id'], 'install-1')
            self.installation.return_value['phase'] = 'cancelled'
            self.assertIsNone(maintenance.maintenance_request('manual'))

    def test_checkpoint_prepares_then_enqueues_and_reopens_exact_directory(self):
        base = self.root / 'model'
        for number in (0, 1):
            path = base / f'archive/{number}/20240102/best/state_dict.pt'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'saved weights')
        conf = base / 'configs'
        conf.mkdir()
        (conf / 'model.yaml').write_text('model: saved\n')
        (base / 'metadata').mkdir()
        lifecycle = base / 'metadata/lifecycle.yaml'
        lifecycle.write_text('state: active\n')
        config = SimpleNamespace(
            module_type='nn', is_null_model=False, base_path=SimpleNamespace(base=base, conf=lambda: conf),
            submodels=['best'], boost_head_config=None, model_num_list=[0, 1], short_test=False,
            beg_date=20240102, end_date=20240103, queue_of_stages=['fit', 'test'],
            model_config=SimpleNamespace(schedule_name=None),
        )
        recorder = Mock(retrained_models=[(20240102, 1)])
        trainer = SimpleNamespace(config=config, record=recorder, model_date=20240102, model_num=1,
                                  data=SimpleNamespace(model_date_list=[20240102, 20240103]),
                                  training_run=SimpleNamespace(run_id='a' * 32), logger=Mock())
        maintenance.publish_request('git', 'new-head')
        with (patch.object(maintenance, 'available', return_value=True),
              patch('src.proj.Save.async_wait_all') as sync):
            @maintenance.checkpointed_script('model')
            def train():
                try:
                    maintenance.checkpoint(trainer)
                finally:
                    self.assertIsNone(maintenance.candidate(self.store))
            with patch.object(recorder, 'purge_retrained_model_preds', side_effect=OSError('cleanup failed')):
                with self.assertRaisesRegex(OSError, 'cleanup failed'):
                    train()
            self.assertFalse((self.root / 'maintenance-resumes').exists())
            sync.reset_mock()
            with patch('src.proj.util.script.task_context.CURRENT_TASK') as current:
                current.get.return_value = SimpleNamespace(email=False, kwargs={'mail_sync': True})
                pause = train()
        assert isinstance(pause, maintenance.TrainingPaused)
        self.assertFalse(pause.ticket['email'])
        self.assertTrue(pause.ticket['mail_sync'])
        sync.assert_called_once_with(raise_first_error=True, caller_name='maintenance checkpoint')
        recorder.purge_retrained_model_preds.assert_called_once_with()
        self.assertEqual(pause.ticket['completed'], [[20240102, 0], [20240102, 1]])
        self.assertEqual(pause.ticket['retrained'], [[20240102, 1]])
        self.assertIn('metadata/lifecycle.yaml', pause.ticket['config_files'])
        request = maintenance.candidate(self.store)
        assert request is not None
        self.assertEqual(request['id'], pause.ticket['id'])
        with maintenance.continuation(pause.ticket):
            self.assertEqual(maintenance.validate_active_checkpoint(), [(20240102, 1)])
            legacy = {k: v for k, v in pause.ticket.items() if k != 'retrained'}
            with maintenance.continuation(legacy):
                self.assertEqual(maintenance.validate_active_checkpoint(), [(20240102, 0), (20240102, 1)])
            args, kwargs = {}, {}
            maintenance.configure_resume(args, kwargs)
            self.assertEqual(args['base_path'], base)
            self.assertEqual((kwargs['resume'], kwargs['stage'], kwargs['end']), (1, 0, 20240103))
            maintenance.validate_remaining_nodes([(20240102, 0), (20240102, 1), (20240103, 0)], [(20240103, 0)])
            (base / 'archive/0/20240102/best/state_dict.pt').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'checkpoint is missing or changed'):
                maintenance.validate_active_checkpoint()
        idle_worklist._queue(request, self.store, {})
        self.assertIsNone(maintenance.candidate(self.store))
        maintenance.cancel(self.store, request['id'])
        self.assertEqual(self.store.get(request['id'])['phase'], 'cancelled')
        self.assertIsNone(maintenance.candidate(self.store))

    def test_old_and_new_saved_tickets_execute_after_lifecycle_move(self):
        from hashlib import sha256

        base = self.root / 'build'
        config = base / 'configs'
        config.mkdir(parents=True)
        old = config / 'lifecycle.yaml'
        old.write_text('state: active\n')
        weight = base / 'archive/0/20240102/best/state_dict.pt'
        weight.parent.mkdir(parents=True)
        weight.write_bytes(b'saved weights')
        ticket = dict(entry='model', worklist=None, model_path=str(base), email=False, short_test=False,
                      completed=[[20240102, 0]], start=20240102, end=20240103, stage=0,
                      weights={weight.relative_to(base).as_posix(): sha256(weight.read_bytes()).hexdigest()})
        tickets = self.root / 'maintenance-resumes'
        tickets.mkdir()
        def save_ticket(name, path):
            saved = dict(ticket, id=name, config_files={path.relative_to(base).as_posix(): sha256(path.read_bytes()).hexdigest()})
            (tickets / f'{name}.json').write_text(json.dumps(saved))
        save_ticket('old', old)
        (base / 'metadata').mkdir()
        current = old.rename(base / 'metadata/lifecycle.yaml')
        save_ticket('new', current)

        def resume(**kwargs):
            args, options = {}, {}
            maintenance.configure_resume(args, options)
            self.assertEqual(args['base_path'], base)
            self.assertEqual(options['resume'], 1)
            self.assertEqual(maintenance.validate_active_checkpoint(), [(20240102, 0)])
            maintenance.validate_remaining_nodes([(20240102, 0), (20240103, 0)], [(20240103, 0)])
            return SimpleNamespace(success=True, execution_success=True)

        entry = Mock(side_effect=resume)
        with (patch.object(sys, 'argv', []),
              patch('src.shared.dynamic_import.dynamic_modules', return_value=[SimpleNamespace(main=entry)])):
            for name in ('old', 'new'):
                training_resume.execute({'id': name})
            self.assertEqual(entry.call_count, 2)
            current.write_text('state: changed\n')
            for name in ('old', 'new'):
                with self.assertRaisesRegex(ValueError, 'metadata/lifecycle.yaml'):
                    training_resume.execute({'id': name})

    def test_daily_waits_for_active_fit_and_takes_priority_over_queued_nn_fit(self):
        production_started, production_done, research_started, research_queued = (Event() for _ in range(4))
        nn_guard = FitLockNN.guard

        def queued_nn_guard(**kwargs):
            research_queued.set()
            return nn_guard(**kwargs)

        def production():
            with FitLock.production_guard(), FitLock.guard():
                production_started.set()
                self.assertTrue(production_done.wait(3))

        def research():
            with FitLock.trainer_guard(try_cuda=True, respect_production=True):
                research_started.set()

        with (ThreadPoolExecutor(max_workers=2) as pool,
              patch.object(FitLockNN, 'LOCK_DIR', self.root),
              patch.object(FitLockNN, 'enabled', return_value=True),
              patch.object(FitLockNN, 'guard', side_effect=queued_nn_guard)):
            try:
                with FitLock.guard(), nn_guard():
                    second = pool.submit(research)
                    self.assertTrue(research_queued.wait(3))
                    first = pool.submit(production)
                    deadline = time.monotonic() + 3
                    while not FitLock.production_requested() and time.monotonic() < deadline:
                        time.sleep(.01)
                    for group in ('research', 'manual'):
                        request = maintenance.maintenance_request(group)
                        assert request is not None
                        self.assertEqual(request['kind'], 'production_model_update')
                    self.assertFalse(production_started.is_set())
                self.assertTrue(production_started.wait(3))
                self.assertFalse(research_started.is_set())
            finally:
                production_done.set()
            first.result(timeout=3)
            second.result(timeout=3)
        self.assertTrue(research_started.is_set())
        self.assertIsNone(maintenance.maintenance_request('research'))

    def test_batch_priority_survives_model_switch_and_releases_after_process_loss(self):
        script = '''
import sys, time
from pathlib import Path
from src.proj.util.script.fit_lock import FitLock

root, role = Path(sys.argv[1]), sys.argv[2]
FitLock.LOCK_DIR = root
guard = (FitLock.production_guard(on_wait=lambda _: (root / 'blocked').touch())
         if role == 'production' else FitLock.guard(respect_production=True))
if role == 'second_research':
    (root / 'second_attempt').touch()
with guard:
    (root / role).touch()
    while not (root / f'{role}-finish').exists():
        time.sleep(.02)
'''

        def spawn(role):
            child = subprocess.Popen([sys.executable, '-c', script, str(self.root), role],
                                     stdout=subprocess.DEVNULL)

            def cleanup():
                if child.poll() is None:
                    child.kill()
                child.wait(timeout=5)

            self.addCleanup(cleanup)
            return child

        def wait_for(marker):
            cutoff = time.monotonic() + 30
            while not (self.root / marker).exists() and time.monotonic() < cutoff:
                time.sleep(.02)
            self.assertTrue((self.root / marker).exists(), marker)

        first = spawn('first_research')
        wait_for('first_research')
        production = spawn('production')
        wait_for('blocked')
        self.assertTrue(FitLock.production_requested())
        self.assertFalse((self.root / 'production').exists())
        (self.root / 'first_research-finish').touch()
        first.wait(timeout=5)
        wait_for('production')

        # This marker is set while production owns the batch slot, between fits.
        second = spawn('second_research')
        wait_for('second_attempt')
        self.assertTrue(FitLock.production_requested())
        self.assertFalse((self.root / 'second_research').exists())
        production.kill()
        production.wait(timeout=5)
        wait_for('second_research')
        self.assertFalse(FitLock.production_requested())
        (self.root / 'second_research-finish').touch()
        second.wait(timeout=5)

    def test_managed_pause_waits_for_exit_and_respects_stop(self):
        ticket = {'id': 'b' * 32, 'entry': 'model', 'managed_parent': 'original',
                  'model_path': '/saved/model', 'worklist': None, 'schedule_name': None,
                  'email': True, 'maintenance': {'kind': 'patch'}}
        maintenance.enqueue(maintenance.TrainingPaused(ticket))
        parent = {'id': 'original', 'phase': 'running', 'owner': idle_queue.OWNER}
        self.store.put(parent)
        self.assertIsNone(maintenance.candidate(self.store))
        self.store.put(dict(parent, phase='error', returncode=-15))
        self.assertIsNone(maintenance.candidate(self.store))
        self.store.put(dict(parent, phase='deferred', returncode=75, suppress_auto_recovery=True))
        self.assertIsNone(maintenance.candidate(self.store))
        self.store.put(dict(parent, phase='error'))  # Parent could not persist its return code before reboot.
        maintenance.record_pause(self.store, parent['id'])
        self.assertFalse(idle_exit_needs_email(self.store, self.store.get(parent['id'])))
        request = maintenance.candidate(self.store)
        assert request is not None
        self.assertEqual(request['id'], ticket['id'])

    def test_script_cleanup_does_not_deliver_pause_as_a_result(self):
        from src.ops.tasks.autorun import AutoRunTask

        task = AutoRunTask('train_model')
        task.catchers = Mock()
        pause = maintenance.TrainingPaused({'maintenance': {'kind': 'git'}})
        with (patch.object(task, 'send_email') as email, patch.object(task, '_finish_delivery') as delivery,
              patch('src.proj.Proj.exit_files.pop_all'), patch('src.proj.Proj.email_attachments.pop_all')):
            task._finish_task(type(pause), pause, None)
        email.assert_not_called()
        delivery.assert_not_called()
        self.assertEqual(task.status, 'Paused')

    def test_fit_checks_after_model_and_date_hooks_and_completes_empty_resume(self):
        from src.res.model.training.base_trainer import BaseTrainer

        events = []
        trainer = Mock()
        trainer.config.model_num_list = [0, 1]
        trainer.iter_model_num_date.return_value = [(20240102, 0), (20240102, 1)]
        trainer.logger.paragraph.return_value = nullcontext()
        trainer.data.datas.date = [20240101]
        trainer.data.d0, trainer.data.d1 = 0, 1
        def dump_node():
            trainer.model_date = trainer.status.model_date
            trainer.model_num = trainer.status.model_num
            events.append('dumped')

        trainer.on_fit_model_end.side_effect = dump_node
        trainer.on_fit_model_date_end.side_effect = lambda: events.append('date closed')
        trainer.on_fit_end_after.side_effect = lambda: events.append('fit closed')

        def pause_on_last_node(current):
            events.append('checked')
            if current.status.model_num == 1:
                raise maintenance.TrainingPaused({'maintenance': {'kind': 'git'}})

        with (patch.object(FitLock, 'trainer_guard', return_value=nullcontext()),
              patch('src.res.model.lifecycle.model_properties.track_phase', return_value=nullcontext()),
              patch('src.res.model.lifecycle.manager.ModelLifecycle.record_node', side_effect=lambda _: events.append('recorded')),
              patch.object(maintenance, 'checkpoint', side_effect=pause_on_last_node)):
            with self.assertRaises(maintenance.TrainingPaused):
                BaseTrainer.stage_fit(trainer)
            self.assertEqual(events, ['dumped', 'recorded', 'checked', 'dumped', 'recorded', 'date closed', 'checked'])
            trainer.iter_model_num_date.return_value = []
            BaseTrainer.stage_fit(trainer)
        self.assertEqual(events[-1], 'fit closed')
        self.assertEqual(events.count('fit closed'), 1)

    def test_setup_and_data_can_pause_a_fresh_fit_without_archived_weights(self):
        from src.res.model.lifecycle.resume_validation import validate_resume

        base = self.root.resolve() / 'new-model'
        conf = base / 'configs'
        conf.mkdir(parents=True)
        (conf / 'model.yaml').write_text('model: saved\n')
        archive = base / 'archive'
        archive.mkdir()
        config = SimpleNamespace(module_type='nn', is_null_model=False, model_config=SimpleNamespace(schedule_name=None),
                                 base_path=SimpleNamespace(base=base, conf=lambda: conf, archive=lambda: archive,
                                                           conf_file=lambda name: conf / f'{name}.yaml', is_null_model=False),
                                 beg_date=20240102, end_date=20240103, short_test=False,
                                 queue_of_stages=['data', 'fit', 'test'], is_resuming=False)
        trainer = SimpleNamespace(config=config, record=Mock(retrained_models=[]), logger=Mock(),
                                  training_run=SimpleNamespace(run_id='d' * 32))
        with (patch.object(maintenance, 'available', return_value=True),
              patch.object(maintenance, 'maintenance_request', return_value={'kind': 'git'}),
              patch('src.proj.Save.async_wait_all')):
            @maintenance.checkpointed_script('model')
            def run_setup():
                maintenance.checkpoint(trainer, after_stage='setup')

            paused = run_setup()
            assert isinstance(paused, maintenance.TrainingPaused)
            self.assertIsNone(paused.ticket['node'])
            self.assertEqual(paused.ticket['completed'], [])
            self.assertEqual(paused.ticket['after_stage'], 'setup')

            config.is_resuming = True
            with self.assertRaisesRegex(FileNotFoundError, 'no saved models'):
                validate_resume(config)
            with maintenance.continuation(paused.ticket):
                validate_resume(config)
                with self.assertRaises(maintenance.TrainingPaused) as data_pause:
                    @maintenance.checkpointed_script('model')
                    def run_data():
                        maintenance.checkpoint(trainer, after_stage='data')
                    run_data()
                self.assertTrue(data_pause.exception.ticket['allow_empty_fit'])
                self.assertEqual(data_pause.exception.ticket['after_stage'], 'data')
        trainer.record.purge_retrained_model_preds.assert_not_called()

    def test_non_production_fit_boundary_resumes_with_test_only(self):
        from src.ops.scheduling import training_scheduler

        base = self.root.resolve() / 'completed-fit'
        conf = base / 'configs'
        conf.mkdir(parents=True)
        node_weight = base / 'archive/0/20240102/best/state_dict.pt'
        node_weight.parent.mkdir(parents=True)
        node_weight.write_bytes(b'weights')
        metadata = base / 'metadata'
        metadata.mkdir()
        (metadata / 'property.jsonl').write_text(json.dumps({'kind': 'build', 'fingerprint': 'f' * 32}) + '\n')
        config = SimpleNamespace(module_type='nn', is_null_model=False, model_config=SimpleNamespace(schedule_name=None),
                                 base_path=SimpleNamespace(base=base, conf=lambda: conf), submodels=['best'],
                                 boost_head_config=None, model_num_list=[0], short_test=False, beg_date=20240102,
                                 end_date=20240103, queue_of_stages=['data', 'fit', 'test'])
        trainer = SimpleNamespace(config=config, data=SimpleNamespace(model_date_list=[20240102]),
                                  record=Mock(retrained_models=[(20240102, 0)]), logger=Mock(),
                                  training_run=SimpleNamespace(run_id='e' * 32))
        admission = {'mode': 'unified', 'kind': 'non_production', 'requested_at': 1, 'resource': 'all'}
        with (training_scheduler.bind(admission), maintenance.model_update_entry(),
              patch.object(training_scheduler, 'pause_request', return_value={'kind': 'training_priority'}),
              patch.object(maintenance, 'maintenance_request', return_value=None),
              patch('src.proj.Save.async_wait_all'), self.assertRaises(maintenance.TrainingPaused) as raised):
            maintenance.checkpoint(trainer, after_stage='fit')
        ticket = raised.exception.ticket
        self.assertEqual(ticket['stage'], 2)
        self.assertEqual(ticket['completed'], [[20240102, 0]])
        self.assertEqual(ticket['retrained'], [[20240102, 0]])
        with maintenance.continuation(ticket):
            self.assertEqual(maintenance.validate_active_checkpoint(), [(20240102, 0)])
        trainer.record.purge_retrained_model_preds.assert_not_called()

    def test_pipeline_checks_stage_boundaries_before_starting_the_next_stage(self):
        from src.res.model.training.base_trainer import BaseTrainer

        events = []
        trainer = Mock(base_path=SimpleNamespace(base=self.root), queue_of_stages=['data', 'fit', 'test'],
                       config=Mock(input_hidden_types=[]), _resume_build=None,
                       callback=SimpleNamespace(callbacks=[]), deferred_saves=None, record=Mock(retrained_models=[]))
        for stage in ('setup', 'data', 'fit', 'test', 'summary'):
            getattr(trainer, f'stage_{stage}').side_effect = lambda name=stage: events.append(name)
        trainer.model_phase_log.return_value = nullcontext()
        with (patch('src.ops.scheduling.training_scheduler.available', return_value=False),
              patch('src.ops.artifact_exchange.research.model_run', return_value=nullcontext()),
              patch('src.proj.util.memory_tracker.ProcessMemoryTracker', return_value=nullcontext(Mock())),
              patch('src.res.model.lifecycle.manager.ModelLifecycle.lock', return_value=nullcontext()),
              patch.object(maintenance, 'checkpoint', side_effect=lambda _, after_stage: events.append(f'after {after_stage}'))):
            BaseTrainer.main_process.__wrapped__(trainer)
        self.assertEqual(events, ['setup', 'after setup', 'data', 'after data', 'fit', 'after fit', 'test', 'summary'])

    def test_automatic_update_checks_finished_writes_and_drains_after_failure(self):
        from src.proj.db.io.async_saver import AsyncSaver

        failed: Future[None] = Future()
        completed: Future[None] = Future()
        failed.set_exception(OSError('prediction write failed'))
        completed.set_result(None)
        with (maintenance.model_update_entry(),
              patch.object(completed, 'result', wraps=completed.result) as wait_for_completed):
            AsyncSaver._register_future(failed, 'model-update-test')
            AsyncSaver._register_future(completed, 'model-update-test')
            self.assertEqual(AsyncSaver.pending_futures('model-update-test'), [])
            with self.assertRaisesRegex(OSError, 'prediction write failed'):
                AsyncSaver.wait_all('model-update-test')
            wait_for_completed.assert_called_once_with()

        with self.assertRaisesRegex(OSError, 'prediction write failed'):
            with maintenance.model_update_entry():
                AsyncSaver._register_future(failed, 'model-update-test')

        AsyncSaver._register_future(failed, 'daily-test')
        self.assertEqual(AsyncSaver.wait_all('daily-test'), [])

    def test_temporary_source_lock_preserves_resume_identity(self):
        from src.shared.model_update_activity import AutomaticUpdateWaiting
        from src.ops.scheduling.recovery import record

        identity = 'b' * 32
        work = 'a' * 32
        parent = 'automatic-parent'
        self.store.put({'id': parent, 'owner': 'idle_worklist', 'task_kind': 'non_production_model_update',
                        'phase': 'deferred', 'returncode': 75, 'model_update_work_id': work})
        model = SimpleNamespace(full_name='nn@gru@downstream')
        maintenance.enqueue(maintenance.TrainingPaused(dict(
            id=identity, entry='model_update', worklist=None, managed_parent=parent,
            model_path=str(self.root / 'downstream'), email=False, schedule_name=None,
            maintenance={'kind': 'git'},
            model_build='fixed', training_priority='non_production')))
        with (patch.object(maintenance, '_update_ticket_model', return_value=model),
              patch('src.res.model.workflow.model_update.automatic_model_eligible', return_value=True),
              patch('src.ops.scheduling.model_update_health.read_health', return_value={})):
            request = next(maintenance.candidates(self.store))
            self.store.put(request | dict(owner='idle_worklist', phase='running', started_at=time.time() - 120))
            with (patch.object(idle_worklist, 'RunStore', return_value=self.store),
                  patch.object(training_resume, 'execute', side_effect=AutomaticUpdateWaiting('source busy'))):
                self.assertEqual(idle_worklist._run_child(identity), 75)
            self.store.put(self.store.get(identity) | dict(phase='deferred', finished_at=time.time() - 61))
            record(self.store, identity, script_outcome='waiting_for_model_input')
            retry = next(maintenance.candidates(self.store))
        self.assertNotEqual(retry['id'], identity)
        self.assertEqual(retry['resume_ticket_id'], identity)
        self.assertEqual(retry['model_update_work_id'], work)

    def test_worker_waits_for_maintenance_without_consuming_queued_resume(self):
        idle_worklist._queue({'id': 'resume', 'task': 'manual', 'version': 'resume',
                              'task_kind': maintenance.TASK}, self.store, {})
        maintenance.publish_request('git', 'new-head')
        with (patch.object(idle_queue, 'runtime_dir', return_value=self.root),
              patch.object(idle_worklist, 'runtime_dir', return_value=self.root),
              patch.object(idle_worklist, 'RunStore', return_value=self.store),
              patch.object(idle_worklist.patch_admission, 'business_lease', return_value=nullcontext()),
              patch('src.proj.util.script.script_lock.ScriptLock', return_value=nullcontext()),
              patch.object(maintenance, 'available', return_value=True),
              patch.object(idle_worklist, '_launch') as launch):
            self.assertEqual(idle_worklist.worker(), 0)
        launch.assert_not_called()
        self.assertEqual(self.store.get('resume')['phase'], 'queued')
