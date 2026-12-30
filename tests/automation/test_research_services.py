"""Research adapters retain scheduler identity and delivery order in the calling process."""
from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, call, patch

from src.ops.artifact_exchange import production, research
from src.ops.scheduling import cuda_admission, research_pause, training_scheduler
from src.res.services import batch_outputs, output_saved, services
from src.shared.training_pause import RLPause, TrainingPaused

__all__ = ['ResearchServicesTest']


class ResearchServicesTest(TestCase):
    def test_standalone_or_other_work_does_not_inherit_rl_pause(self):
        check = services().check_rl_priority
        save = Mock()
        with patch.object(training_scheduler, 'pause_request') as priority, \
                patch.object(research_pause, 'checkpoint_request') as checkpoint:
            for current in (None, {'kind': 'manual'}):
                with patch.object(training_scheduler, 'current', return_value=current):
                    check(save)
            priority.assert_not_called()
            checkpoint.assert_not_called()
            save.assert_not_called()

    def test_higher_priority_saves_before_yielding_and_retains_ticket(self):
        reason = {'kind': 'training_priority', 'priority': 'idle'}
        save = Mock()
        with patch.object(training_scheduler, 'current', return_value={'kind': 'idle', 'task_priority': 'rl'}), \
                patch.object(training_scheduler, 'pause_request', return_value=reason), \
                patch.object(research_pause, 'checkpoint_request') as checkpoint:
            with self.assertRaises(RLPause) as pause:
                services().check_rl_priority(save)
            self.assertIsInstance(pause.exception, TrainingPaused)
            self.assertIs(pause.exception.reason, reason)
            self.assertEqual(pause.exception.ticket, {'maintenance': reason})
            save.assert_called_once_with()
            checkpoint.assert_not_called()
            with self.assertRaises(OSError):
                services().check_rl_priority(Mock(side_effect=OSError('disk full')))

    def test_operator_pause_requires_an_owned_durable_checkpoint(self):
        reason = {'kind': 'research_pause', 'id': 'sample'}
        events = Mock()
        with patch.object(training_scheduler, 'current', return_value={'kind': 'rl'}), \
                patch.object(training_scheduler, 'pause_request', return_value=None), \
                patch.object(research_pause, 'checkpoint_request', return_value=reason), \
                patch.object(research_pause, 'mark_saving', events.mark), \
                patch.object(research_pause, 'commit_checkpoint', events.commit):
            check = services().check_rl_priority
            check()
            events.mark.return_value = False
            check(events.save)
            self.assertEqual(events.mock_calls, [call.mark(reason)])
            events.reset_mock()
            events.mark.return_value = True
            events.save.side_effect = OSError('incomplete')
            check(events.save)
            self.assertEqual(events.mock_calls, [call.mark(reason), call.save(), call.mark(reason, 'save_failed')])
            events.save.side_effect = None
            for owned in (False, True):
                events.reset_mock()
                events.commit.return_value = owned
                if owned:
                    with self.assertRaises(RLPause):
                        check(events.save)
                else:
                    check(events.save)
                self.assertEqual([step[0] for step in events.mock_calls], ['mark', 'save', 'commit'])
                self.assertIs(events.commit.call_args.args[0], reason)

    def test_cached_adapter_rechecks_cuda_on_every_invocation(self):
        with patch.object(cuda_admission, 'require_training_cuda', side_effect=[None, RuntimeError('offline')]) as check:
            services().require_training_cuda()
            with self.assertRaisesRegex(RuntimeError, 'offline'):
                services().require_training_cuda()
            self.assertEqual(check.call_count, 2)

    def test_study_registration_uses_active_training_collector(self):
        path = Path(self.enterContext(TemporaryDirectory())) / 'study.sqlite3'
        with patch.object(research, 'publish_safe') as publish:
            token = research.MODEL_ARTIFACTS.set([])
            try:
                services().register_study(path, 'boost', 'trial')
                study, = research.MODEL_ARTIFACTS.get() or []
                self.assertEqual((study.source, study.kind, study.category, study.name, study.experiment),
                                 (path, 'optuna', 'model_training', 'boost', 'boost'))
                publish.assert_not_called()
            finally:
                research.MODEL_ARTIFACTS.reset(token)
            services().register_study(path, 'boost', 'trial')
            publish.assert_called_once_with('optuna', 'trial', [study], 'success')

    def test_nested_production_batch_keeps_pending_writes_on_failure(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        path = root / 'data/Export/factor_model_account/demo/example.tar'
        pending: Future[bool] = Future()
        active = (object(), root)

        @batch_outputs()
        def analyze():
            with batch_outputs():
                output_saved(path, pending)
            publish.assert_not_called()
            raise RuntimeError('report failed')

        with patch.object(production, '_publisher_safe', return_value=active) as start, \
                patch.object(production, '_publish_safe') as publish:
            with self.assertRaisesRegex(RuntimeError, 'report failed'):
                analyze()
            start.assert_called_once_with()
            publish.assert_called_once_with([(path, pending)], active)
        self.assertIsNone(production._SAVES.get())
