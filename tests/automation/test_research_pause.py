"""Research-only admission, generation isolation and durable checkpoint tests."""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
import unittest
from unittest.mock import patch

import psutil

from src.automation.scheduling import idle_worklist, research_pause, training_scheduler
from src.automation.scheduling.runtime import RunStore

__all__ = ['ResearchPauseTest']


class ResearchPauseTest(unittest.TestCase):
    def test_checkpoint_cannot_lose_failed_write(self):
        from concurrent.futures import Future
        from unittest.mock import Mock
        from src.automation.scheduling import training_maintenance as tm
        from src.proj.db.io.async_saver import AsyncSaver

        trainer = Mock(queue_of_stages=["test"])
        trainer.record.retrained_models = []
        trainer.record.test_predictions_purged = False
        trainer.config.module_type = "nn"
        trainer.config.is_null_model = False
        failure = Future()
        failure.set_exception(OSError("prediction write failed"))
        with (
            patch(
                "src.automation.scheduling.model_update_health.read_health",
                return_value={},
            ),
            patch(
                "src.automation.scheduling.model_update_health.production_checkpoint"
            ),
            patch.object(tm, "checkpoint_group", return_value="research"),
            patch.object(tm, "maintenance_request", return_value=None),
            patch(
                "src.automation.scheduling.training_scheduler.pause_request",
                return_value=None,
            ),
            patch(
                "src.automation.scheduling.research_pause.checkpoint_request",
                return_value={"kind": "research_pause", "id": "p"},
            ),
            patch(
                "src.automation.scheduling.research_pause.mark_saving",
                return_value=True,
            ),
            self.assertRaisesRegex(OSError, "prediction write failed"),
            tm.model_update_entry(),
        ):
            AsyncSaver._register_future(failure, "prediction")
            tm.checkpoint(trainer, testing=True)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.store = RunStore(self.root / 'runs.sqlite')
        self.now = time()
        for item in (patch.object(research_pause, 'runtime_dir', return_value=self.root),
                     patch.object(idle_worklist, 'runtime_dir', return_value=self.root),
                     patch.object(research_pause, 'RunStore', return_value=self.store),
                     patch.object(research_pause, 'boot_id', return_value='boot')):
            item.start()
            self.addCleanup(item.stop)

    def _pause(self, identity='1' * 32, *, mode='new', when=None, generation=None, minutes=60):
        instant = self.now if when is None else when
        return research_pause.apply(request_id=identity, actor='codex', issued=instant, now=instant,
                                    mode=mode, generation=generation, minutes=minutes)

    def test_pause_keeps_manual_and_production_eligible_and_expires(self):
        result = self._pause()
        self.assertTrue(result['active'])
        self.assertTrue(research_pause.blocks_kind('idle'))
        self.assertTrue(research_pause.blocks_kind('rl'))
        self.assertTrue(research_pause.blocks_kind('non_production'))
        self.assertFalse(research_pause.blocks_kind('manual'))
        self.assertFalse(research_pause.blocks_kind('production'))
        self.assertFalse(research_pause.blocks_run({'owner': 'idle_worklist', 'task_kind': 'maintenance_resume'}))
        self.assertIsNone(research_pause.active(now=self.now + 3600))
        self.assertEqual(result['expires_at'], self._pause()['expires_at'])
        with training_scheduler.admit('idle', 'isolated', wait=False) as decision:
            self.assertIsNone(decision)

    def test_early_resume_cannot_clear_a_later_generation(self):
        first = self._pause()
        closed = self._pause('2' * 32, mode='resume', when=self.now + 1, generation=str(first['generation']))
        self.assertFalse(closed['active'])
        newer = self._pause('3' * 32, when=self.now + 2, minutes=10)
        with self.assertRaises(ValueError):
            self._pause('4' * 32, mode='resume', when=self.now + 3, generation=str(first['generation']))
        with self.assertRaises(ValueError):
            self._pause()
        self.assertEqual(research_pause.status(now=self.now + 5)['generation'], newer['generation'])

    def test_only_verified_target_commits_after_checkpoint_and_resume_cancels_uncommitted(self):
        start = psutil.Process().create_time()
        self.store.put({'id': 'a' * 32, 'owner': 'idle_worklist', 'phase': 'running',
                        'pid': os.getpid(), 'process_created': start, 'boot_id': 'boot',
                        'research_pause_contract': 1})
        self.store.put({'id': 'b' * 32, 'owner': 'idle_worklist', 'phase': 'running',
                        'task_kind': 'factor_sequence', 'pid': os.getpid(),
                        'process_created': start, 'boot_id': 'boot', 'research_pause_contract': 1})
        result = self._pause(mode='yield')
        self.assertEqual(result['target_count'], 2)
        with patch.dict(os.environ, {'LEARNDL_MANAGED_RUN': 'b' * 32}):
            self.assertIsNone(research_pause.checkpoint_request())
        with patch.dict(os.environ, {'LEARNDL_MANAGED_RUN': 'a' * 32}):
            reason = research_pause.checkpoint_request()
            assert reason is not None
            self.assertTrue(research_pause.mark_saving(reason))
            prepared = []
            self.assertTrue(research_pause.commit_checkpoint(reason, lambda: prepared.append(True)))
            self.assertEqual(prepared, [True])
            self.assertIsNone(research_pause.checkpoint_request())
            self.assertFalse(research_pause.commit_checkpoint(reason, lambda: prepared.append(False)))
        self._pause('2' * 32, mode='resume', when=self.now + 1, generation=str(result['generation']))
        with patch.dict(os.environ, {'LEARNDL_MANAGED_RUN': 'a' * 32}):
            self.assertIsNone(research_pause.checkpoint_request())
        self.assertEqual(prepared, [True])
