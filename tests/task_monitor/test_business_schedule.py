"""Exercise read-only scheduling summaries against isolated scheduler receipts."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

from src.api.task_monitor import business_schedule
from src.ops.paths import config_directory
from src.ops.scheduling.config import load_config
from src.ops.scheduling.recovery import record
from src.ops.scheduling.runtime import RunStore

__all__ = []


class BusinessScheduleTest(unittest.TestCase):
    def test_continuous_maintenance_uses_job_switch_with_task_still_enabled(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            config = load_config(config_directory(), 'mengkjin-server')
            config['tasks']['continuous_maintenance']['enabled'] = True
            with (patch.object(business_schedule, '_planned_training', return_value=[]),
                  patch.object(business_schedule, '_control_state', return_value=(None, {'continuous_maintenance'}))):
                for enabled, status in [(False, 'disabled'), (True, 'waiting')]:
                    config['watchdog']['jobs']['continuous_maintenance']['enabled'] = enabled
                    (directory / 'installed.json').write_text(json.dumps(config))
                    result = business_schedule.snapshot(directory)
                    assert result is not None
                    service = result['services']['continuous_maintenance']
                    self.assertEqual((service['enabled'], service['status']), (enabled, status))

    def test_missing_schedule_does_not_create_runtime_state(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp) / 'scheduling'
            self.assertIsNone(business_schedule.snapshot(directory))
            self.assertFalse(directory.exists())

    def test_receipts_calendar_order_and_training_evidence(self):
        zone = ZoneInfo('Asia/Shanghai')
        now = datetime(2026, 12, 5, 0, 5, tzinfo=zone).timestamp()
        with TemporaryDirectory() as temp:
            directory = Path(temp).resolve()
            config = load_config(config_directory(), 'mengkjin-server')
            (directory / 'installed.json').write_text(json.dumps(config))
            runtime = RunStore(directory / 'runs.sqlite')
            runtime.put({'id': 'daily-success', 'task': 'daily_update', 'phase': 'complete', 'finished_at': now - 60})
            runtime.put({'id': 'daily-forced', 'task': 'daily_update_force', 'phase': 'error', 'finished_at': now - 30})
            runtime.put({'id': 'night-legacy', 'task': 'rcquant_sec_none', 'phase': 'complete', 'finished_at': now - 300})
            runtime.put({'id': 'trained', 'task': 'gru_daily', 'owner': 'idle_worklist', 'phase': 'complete',
                         'finished_at': now - 600})
            runtime.put({'id': 'factor', 'task': 'factor_work', 'owner': 'idle_worklist', 'task_kind': 'factor_sequence',
                         'phase': 'complete', 'finished_at': now - 15})
            runtime.put({'id': 'queued', 'task': 'astgnn_15m', 'owner': 'idle_worklist', 'phase': 'queued',
                         'queued_at': now - 1, 'retry_not_before': now + 20})
            record(runtime, 'trained', model_path='/model/root/nn@gru_daily')
            with (patch.object(business_schedule, '_planned_training', return_value=['gru_weekly']) as plan,
                  patch.object(business_schedule, '_control_state', return_value=(now + 30, {'weekly_update'}))):
                result = business_schedule.snapshot(directory, now=now)
            assert result is not None
            plan.assert_called_once_with({'astgnn_15m'})
            self.assertEqual(result['paused_until'], now + 30)
            services = result['services']
            for name, hour, minute in [('announcement_update', 7, 15), ('storage_insights', 8, 30)]:
                self.assertEqual(services[name].get('next_at'), datetime(2026, 12, 5, hour, minute, tzinfo=zone).timestamp())
            production = services['production_model_update']
            next_at = production.get('next_at')
            assert next_at is not None
            self.assertEqual(datetime.fromtimestamp(next_at, zone),
                             datetime(2026, 12, 5, 0, 10, tzinfo=zone))
            self.assertEqual(services['weekly_update']['status'], 'waiting')
            self.assertEqual(services['daily_update'].get('last_completed_at'), now - 60)
            self.assertEqual(services['daily_update'].get('last_outcome'), 'error')
            self.assertEqual(services['nightly_maintenance'].get('last_completed_at'), now - 300)
            self.assertNotIn('next_at', services['continuous_maintenance'])
            training = services['idle_worklist']
            self.assertEqual(training.get('last_training'), {'schedule': 'gru_daily', 'model': 'nn@gru_daily'})
            self.assertEqual(training.get('training'),
                             [{'schedule': 'astgnn_15m', 'phase': 'queued', 'retry_at': now + 20}])
