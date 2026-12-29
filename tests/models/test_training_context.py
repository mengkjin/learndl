"""Service boundaries, ordered resource cleanup and checkpoint handoff for model training."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from src.ops.scheduling import training_maintenance, training_scheduler
from src.ops.scheduling.training_context import ManagedTrainingContext
from src.res.model.training import BaseTrainer, ModelTrainer, TrainingContext
from src.res.model.training.context import current_context


class TrainingContextTest(TestCase):
    def test_standalone_hooks_and_trainer_import_do_not_start_operations(self):
        subprocess.run([sys.executable, '-B', '-c', """
import sys
from src.res.model.training import ModelTrainer, TrainingContext
from src.res.model.training.context import current_context
with TrainingContext().activate():
    assert not current_context().scheduler_available()
    assert not current_context().validate_active_checkpoint()
assert not [name for name in sys.modules if name.startswith('src.ops.')]
"""], cwd=Path(__file__).resolve().parents[2], timeout=60, check=True)

    def test_standalone_scope_restores_and_batch_entrypoints_force_managed_services(self):
        outer = current_context()
        self.assertIsInstance(outer, ManagedTrainingContext)
        standalone = TrainingContext()
        with standalone.activate():
            with self.assertRaisesRegex(RuntimeError, 'cancelled'), TrainingContext().activate():
                self.assertIsNot(current_context(), standalone)
                raise RuntimeError('cancelled')
            self.assertIs(current_context(), standalone)
            with (patch.object(ManagedTrainingContext, 'update_models', side_effect=lambda *a, **kw: current_context()),
                  patch.object(ManagedTrainingContext, 'resume_testing', side_effect=lambda *a, **kw: current_context())):
                self.assertIs(ModelTrainer.update_models(), outer)
                self.assertIs(ModelTrainer.resume_testing(), outer)
            self.assertIs(current_context(), standalone)
        self.assertIs(current_context(), outer)

    def test_unavailable_dependency_snapshot_never_falls_back_to_standalone_training(self):
        from src.proj import MACHINE, Proj
        from src.res.model.lifecycle.manager import ModelLifecycle

        with (patch.object(MACHINE, 'cuda_server', True), patch.object(Proj.exit_files, 'ban'),
              patch('src.ops.scheduling.model_dependency_snapshot.load_graph', side_effect=OSError('offline')),
              patch.object(ModelLifecycle, 'inspect_registered') as scan, TrainingContext().activate()):
            result = ModelTrainer.update_models(production_notice=Mock())
            self.assertEqual(result.outcome, 'deferred')
            self.assertIn('offline', result.reason)
            scan.assert_not_called()

    def test_manual_and_schedule_hold_admission_through_delivery_and_record_pauses(self):
        events: list[str] = []
        root = Path(self.enterContext(TemporaryDirectory()))
        trainer = Mock(base_path=Mock(base=root), queue_of_stages=['data', 'fit'], _resume_build=None,
                       deferred_saves=None, record=Mock(retrained_models=[]))
        trainer.config.input_hidden_types = []
        trainer.config.queue_of_stages = trainer.queue_of_stages
        trainer.config.try_cuda = True
        trainer.config.base_path.full_name = 'nn@gru@example'
        trainer.stage_setup.side_effect = lambda *, before_prepare: before_prepare(trainer.config)
        trainer.go.side_effect = lambda: BaseTrainer.main_process(trainer)
        trainer.model_phase_log.side_effect = lambda _: nullcontext()

        @contextmanager
        def bound(kind: str):
            events.append(f'enter {kind}')
            try:
                yield
            finally:
                events.append(f'exit {kind}')

        ticket = {'maintenance': {'kind': 'git'}, 'node': [20240102, 1], 'after_stage': 'data'}
        pause_run = False

        def checkpoint(_trainer, *, after_stage):
            events.append(f'checkpoint {after_stage}')
            if pause_run and after_stage == 'data':
                raise training_maintenance.TrainingPaused(ticket)

        with (patch.object(ModelTrainer, 'initialize', return_value=trainer),
              patch('src.ops.scheduling.maintenance_gate.script_permit', side_effect=lambda: bound('permit')),
              patch.object(training_scheduler, 'available', return_value=True),
              patch.object(training_scheduler, 'admit', side_effect=lambda *a, **kw: bound('admission')) as admit,
              patch('src.proj.util.script.fit_lock.FitLockNN.enabled', return_value=True),
              patch.object(training_maintenance, 'checkpoint_group', return_value='manual'),
              patch.object(training_maintenance, 'checkpoint', side_effect=checkpoint),
              patch.object(training_maintenance, 'validate_active_checkpoint', return_value=[(20230103, 0)]),
              patch.object(training_maintenance, 'previous_training_run', return_value='parent'),
              patch('src.ops.scheduling.model_update_notifications.mark_phase', side_effect=events.append),
              patch('src.ops.artifact_exchange.research.model_run', side_effect=lambda _: bound('delivery')),
              patch('src.proj.util.memory_tracker.ProcessMemoryTracker', return_value=nullcontext(Mock())),
              patch('src.res.model.lifecycle.manager.ModelLifecycle.lock', side_effect=lambda: bound('model')),
              patch('src.res.model.lifecycle.training_history.TrainingRun') as history,
              patch('src.proj.Save.async_wait_all')):
            history.return_value.data = {}
            ModelTrainer.train('gru')
            admit.assert_called_once_with('manual', 'nn@gru@example', resource='nn', checkpointable=True)
            self.assertEqual(trainer.record.retrained_models, [(20230103, 0)])
            self.assertEqual(history.return_value.data['resumed_from_training_run'], 'parent')
            history.return_value.finish.assert_called_once_with('success')
            self.assertEqual(events, ['enter permit', 'setup', 'enter admission', 'enter model',
                                      'checkpoint setup', 'enter delivery', 'data', 'checkpoint data',
                                      'fit', 'reports', 'exit delivery', 'exit model', 'exit admission', 'exit permit'])
            events.clear()
            pause_run = True
            with self.assertRaises(training_maintenance.TrainingPaused):
                ModelTrainer.schedule('example')
            history.return_value.finish.assert_called_with('paused')
            self.assertEqual(history.return_value.data['checkpoint_stage'], 'data')
            self.assertEqual(history.return_value.data['checkpoint_node'], ticket['node'])
            self.assertEqual(events, ['enter permit', 'setup', 'enter admission', 'enter model',
                                      'checkpoint setup', 'enter delivery', 'data', 'checkpoint data',
                                      'exit delivery', 'exit model', 'exit admission', 'exit permit'])
