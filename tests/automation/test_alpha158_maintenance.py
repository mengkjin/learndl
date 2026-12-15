"""Exercise Alpha158 maintenance with temporary ledgers and synthetic publications."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.ops import maintenance_stages as stages, maintenance_work as work
from src.ops.maintenance_jobs import alpha158 as job
from src.ops.scheduling import data_maintenance as control

__all__ = ['Alpha158MaintenanceTest']

_DATES = [20100104, 20100105, 20101231, 20110104, 20110105]


class Alpha158MaintenanceTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(job, 'PATH')).local = self.root
        self.enterContext(patch.object(job, 'MACHINE')).name = 'fixture'
        self.enterContext(patch.object(job, 'disk_reserve_gib', return_value=0))
        for module in (work, stages, control):
            self.enterContext(patch.object(module, 'runtime_dir', return_value=self.root))
        self.guard = control.Checkpoint()
        self.pulse = self.enterContext(patch.object(control.Checkpoint, '__call__'))
        self.end = self.enterContext(patch.object(job.Alpha158Updater, 'available_end', return_value=_DATES[-2]))
        self.calendar = self.enterContext(patch.object(job, 'CALENDAR'))
        self.calendar.range.side_effect = lambda start, end, **kwargs: [d for d in _DATES if start <= d <= end]
        self.enterContext(patch.object(job, 'DB')).path.side_effect = self._path
        self.stream = self.enterContext(patch.object(job.Alpha158Updater, 'iter_backfill', side_effect=self._publish))
        self.overwrite = False

    def _path(self, src, key, day):
        self.assertEqual((src, key), ('exposure', 'alpha158'))
        return self.root / f'{day}.feather'

    def _publish(self, dates, *, overwrite, checkpoint):
        self.assertEqual(overwrite, self.overwrite)
        for day in dates:
            checkpoint(day)
            self._path('exposure', 'alpha158', day).write_bytes(b'published')
            yield day

    def execute(self):
        return job.run(self.guard, 0.)[0]

    def test_registration_and_upgrade_resume_on_frozen_calendar(self):
        task = next(item for item in work._continuous() if item.identity == 'alpha158_backfill')
        self.assertEqual(task.revision, job._REVISION)
        from importlib import import_module

        module, action = task.handler.split(':')
        self.assertIs(getattr(import_module(module), action), job.run)
        self.assertEqual(task.stages, {'values': {'revision': 'v1', 'after': []}})
        stages.reconcile([task], 1, 'initial')
        reports = stages.StageReports()
        reports.job = task
        self.guard.stage_reports = reports

        def upgrade(**position):
            if position.get('item') == '20101231':
                raise control.MaintenanceYield('version upgrade')

        def state():
            with closing(work._db()) as db:
                return db.execute('SELECT state,progress FROM continuous_stages').fetchone()

        self.pulse.side_effect = upgrade
        with reports.capture(), self.assertRaises(control.MaintenanceYield):
            self.execute()
        self.assertEqual(state(), ('active', 3))
        self.assertEqual([c.args[0] for c in self.stream.call_args_list], [[20110104], _DATES[:3]])
        self.end.return_value = _DATES[-1]
        self.stream.reset_mock()
        self.pulse.side_effect = None
        with reports.capture():
            self.assertEqual(self.execute(), 'complete')
            self.assertEqual(self.execute(), 'complete')
        self.assertEqual(state(), ('complete', 4))
        self.assertEqual([c.args[0] for c in self.stream.call_args_list], [[20101231]])
        self.calendar.range.assert_called_once_with(20100101, 20110104, until_today=False)
        self.assertEqual(self.guard.work_progress, dict(step='alpha158', done=4, total=4, unit='dates',
                                                       last_completed='20101231'))

    def test_empty_calendar_missing_warmup_and_replaced_output_remain_recoverable(self):
        self.end.return_value = 0
        self.assertEqual(self.execute(), 'waiting on data')
        self.stream.assert_not_called()
        self.end.return_value = _DATES[-2]

        def missing(dates, **kwargs):
            if dates[0] == 20100104:
                yield from self._publish(dates[:2], **kwargs)
                raise FileNotFoundError('trade/day warm-up partition')
            yield from self._publish(dates, **kwargs)

        self.stream.side_effect = missing
        self.assertEqual(self.execute(), 'waiting on data')
        self._path('exposure', 'alpha158', 20100104).unlink()
        self._path('exposure', 'alpha158', 20100105).write_bytes(b'changed')
        self.stream.reset_mock()
        self.stream.side_effect = self._publish
        self.end.return_value = 20101231
        self.assertEqual(self.execute(), 'waiting on data')
        self.stream.assert_not_called()
        self.end.return_value = _DATES[-1]
        self.assertEqual(self.execute(), 'complete')
        self.assertEqual([c.args[0] for c in self.stream.call_args_list], [_DATES[:3]])

    def test_only_contract_changes_and_rollback_force_recalculation(self):
        task = next(item for item in work._continuous() if item.identity == 'alpha158_backfill')
        stages.reconcile([], 1, 'before registration')
        reports = stages.StageReports()
        self.guard.stage_reports = reports
        for version, overwrite in [('v1', False), ('v2', True), ('v1', True)]:
            task = task._replace(stages={'values': work.StageContract(revision=version, after=[])})
            stages.reconcile([task], 1, version)
            reports.job = task
            self.overwrite = overwrite
            self.stream.reset_mock()
            with reports.capture():
                self.assertEqual(self.execute(), 'complete')
                self.assertEqual(self.execute(), 'complete')
            self.assertEqual(self.stream.call_count, 2)
        self.calendar.range.assert_called_once()

    def test_incomplete_or_unpublished_batches_cannot_record_completion(self):
        for dates, error in [([], 'omitted'), ([20110104], 'publication missing'), ([20110105], 'Unexpected')]:
            with self.subTest(dates=dates):
                self.stream.side_effect = None
                self.stream.return_value = iter(dates)
                with self.assertRaisesRegex(RuntimeError, error):
                    self.execute()
        self.stream.side_effect = self._publish
        self.assertEqual(self.execute(), 'complete')
