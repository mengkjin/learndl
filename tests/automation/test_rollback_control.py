"""Verify the durable rollback admission barrier with isolated control directories."""
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.automation.scheduling import channels, priority, rollback_control, task_pause, training_maintenance
from src.automation.scheduling.autofix_store import Store, initialize
from src.automation.scheduling.maintenance_gate import MaintenanceBusy, permit


class RollbackControlTest(unittest.TestCase):
    def setUp(self):
        temp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.control = temp / 'control'
        initialize(self.control, temp / 'checkout')
        self.store = Store(self.control)
        priority.initialize(self.store)
        channels.initialize(self.store)
        self.window = rollback_control.RollbackWindow(20261211, 20261214, 20261215, 20261116)
        self.config = {'scheduler_version': 3, 'rollback_admission': 1}
        for name in ('channels', 'config', 'priority'):
            self.enterContext(patch(f'src.automation.scheduling.{name}.installed_config', return_value=self.config))
        self.enterContext(patch('src.automation.scheduling.install_flow.check_business_tasks'))
        self.enterContext(patch('src.automation.scheduling.install_request.reconcile', return_value={}))
        self.enterContext(patch('src.automation.scheduling.install_request.current', return_value={}))
        self.enterContext(patch('src.automation.scheduling.maintenance_gate._script_code_lease',
                                side_effect=nullcontext))
        self.enterContext(patch.object(rollback_control, 'state_dir', return_value=self.control))

    def test_failure_keeps_the_same_scope_and_replays_queue_once(self):
        self.store.enqueue('daily_update', 10)
        identity = None
        with self.assertRaisesRegex(ValueError, 'verify failed'):
            with rollback_control.rollback_admission(self.window, directory=self.control) as work:
                identity = work.id
                raise ValueError('verify failed')

        self.assertTrue(task_pause.paused(self.control))
        self.assertFalse(task_pause.paused(self.control, scope='system'))
        self.assertEqual(training_maintenance.maintenance_request('research'),
                         {'kind': 'data_rollback', 'id': identity})
        self.assertIn('data rollback', task_pause.control('resume-tasks', self.control))
        self.assertTrue(task_pause.paused(self.control))
        for group in ('data', 'independent', 'manual', 'research', 'autofix:one'):
            with self.subTest(group=group), self.assertRaisesRegex(MaintenanceBusy, 'rollback'):
                with permit(directory=self.control, blocking=False, task_class=group):
                    self.fail('Affected business admitted during rollback')
        with permit(directory=self.control, blocking=False, task_class='system'):
            self.assertTrue(rollback_control.active(self.control))

        with self.assertRaisesRegex(ValueError, 'different window'):
            changed = rollback_control.RollbackWindow(20261211, 20261214, 20261216, 20261116)
            with rollback_control.rollback_admission(changed, directory=self.control):
                self.fail('Different rollback accepted')

        with rollback_control.rollback_admission(self.window, directory=self.control) as work:
            self.assertEqual(work.id, identity)
        self.assertFalse(task_pause.paused(self.control))
        self.assertEqual(self.store.scheduled(), [('daily_update:10', 'daily_update')])
        self.assertEqual(task_pause.replay_slots(self.store), {'daily_update:10'})

    def test_replay_commit_before_interruption_does_not_duplicate_queued_work(self):
        self.store.enqueue('daily_update', 10)
        preserve = task_pause.preserve_calendar_slots

        def interrupt_after_replay(directory, cutoff):
            preserve(directory, cutoff)
            raise OSError('interrupted after calendar replay')

        identity = None
        with (patch.object(task_pause, 'preserve_calendar_slots', side_effect=interrupt_after_replay),
              self.assertRaisesRegex(OSError, 'interrupted after calendar replay')):
            with rollback_control.rollback_admission(self.window) as pending:
                identity = pending.id
        self.assertTrue(rollback_control.active(self.control))
        self.assertEqual(task_pause.replay_slots(self.store), {'daily_update:10'})
        with rollback_control.rollback_admission(self.window) as resumed:
            self.assertEqual(resumed.id, identity)
        self.assertFalse(rollback_control.active(self.control))
        self.assertEqual(self.store.scheduled(), [('daily_update:10', 'daily_update')])
        self.assertEqual(task_pause.replay_slots(self.store), {'daily_update:10'})

    def test_existing_operator_pause_survives_verified_rollback(self):
        task_pause.control('pause-tasks', self.control, scope='business')
        with rollback_control.rollback_admission(self.window, directory=self.control):
            self.assertTrue(task_pause.paused(self.control))
        self.assertTrue(task_pause.paused(self.control))
        task_pause.control('resume-tasks', self.control, scope='business')
        self.assertFalse(task_pause.paused(self.control))

    def test_nested_admission_and_old_install_cannot_write_request(self):
        with permit(directory=self.control, blocking=False, task_class='manual'):
            with self.assertRaisesRegex(MaintenanceBusy, 'inside an admitted'):
                with rollback_control.rollback_admission(self.window, directory=self.control):
                    self.fail('Nested rollback admitted')
        self.config.pop('rollback_admission')
        with self.assertRaisesRegex(RuntimeError, 'current Watchdog'):
            with rollback_control.rollback_admission(self.window, directory=self.control):
                self.fail('Outdated scheduler admitted the writer')
        self.assertFalse(rollback_control.active(self.control))

    def test_abrupt_process_exit_does_not_release_business_admission(self):
        worker = """from contextlib import nullcontext
import os
from pathlib import Path
import sys
from unittest.mock import patch
from src.automation.scheduling.rollback_control import RollbackWindow, rollback_admission
config = {'scheduler_version': 3, 'rollback_admission': 1}
with (patch('src.automation.scheduling.channels.installed_config', return_value=config),
      patch('src.automation.scheduling.config.installed_config', return_value=config),
      patch('src.automation.scheduling.priority.installed_config', return_value=config),
      patch('src.automation.scheduling.install_request.reconcile', return_value={}),
      patch('src.automation.scheduling.install_flow.check_business_tasks'),
      patch('src.automation.scheduling.maintenance_gate._script_code_lease', side_effect=nullcontext)):
    with patch('src.automation.scheduling.rollback_control.state_dir', return_value=Path(sys.argv[1])), \
         rollback_admission(RollbackWindow(20261211, 20261214, 20261215, 20261116), directory=Path(sys.argv[1])):
        os._exit(73)
"""
        process = subprocess.run([sys.executable, '-c', worker, str(self.control)], timeout=15)
        self.assertEqual(process.returncode, 73)
        self.assertTrue(task_pause.paused(self.control))
        original = rollback_control.request(self.control)
        with rollback_control.rollback_admission(self.window, directory=self.control) as recovered:
            self.assertEqual(recovered, original)
        self.assertFalse(rollback_control.active(self.control))

    def test_another_checkouts_control_directory_cannot_admit_writer(self):
        alternate = self.control.parent / 'other'
        initialize(alternate, self.control.parent / 'separate-checkout')
        with self.assertRaisesRegex(ValueError, 'active Watchdog control directory'):
            with rollback_control.rollback_admission(self.window, directory=alternate):
                self.fail('Rollback acquired a different checkout’s locks')
        self.assertFalse(rollback_control.active(alternate))
        self.assertFalse(rollback_control.active(self.control))

    def test_corrupt_marker_holds_admission(self):
        (self.control / 'data-rollback.json').write_text('{partial')
        self.assertTrue(task_pause.paused(self.control))
        with self.assertRaisesRegex(RuntimeError, 'unreadable'):
            with rollback_control.rollback_admission(self.window, directory=self.control):
                self.fail('Corrupt rollback state was replaced')
