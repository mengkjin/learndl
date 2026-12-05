"""Exercise operator-facing maintenance events without production data or SMTP."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zoneinfo import ZoneInfo

from src.automation import maintenance_nights as nights, maintenance_stages as stages, maintenance_work as work
from src.automation.scheduling import data_maintenance as control

NIGHT = 'nightly_maintenance'
BEIJING = ZoneInfo('Asia/Shanghai')


def stamp(value):
    return datetime.fromisoformat(value).replace(tzinfo=BEIJING).timestamp()


class MaintenanceReportingTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        for module in (work, stages, control):
            self.enterContext(patch.object(module, 'runtime_dir', return_value=self.root))
        self.config = {'watchdog': {'jobs': {control.TASK: {'enabled': True}}},
                       'tasks': {NIGHT: {'enabled': True}},
                       'schedules': {NIGHT: {'task': NIGHT, 'days': 'daily', 'times': ['21:00']}}}
        self.night_job = work.Job('rcquant_alt_minutes', 'history_v1', '')

    def notices(self, channel):
        with closing(work._db()) as db:
            return db.execute('SELECT status,detail,smtp,path FROM notices LEFT JOIN notice_logs USING(id) '
                              'WHERE channel=? ORDER BY notices.rowid', (channel,)).fetchall()

    def attempt(self, when, outcome):
        slot = stamp(when)
        with patch.object(work.time, 'time', return_value=slot + 100):
            nights.begin(slot, slot + 11400, [self.night_job], 'managed')
            work.run_work(NIGHT, [self.night_job], Mock(return_value=outcome), Mock(), night=slot)

    def test_quota_repeat_zero_and_same_night_completion(self):
        self.attempt('2026-12-01T21:00', ('backfill quota reached', 'published 18'))
        self.attempt('2026-12-02T21:00', ('backfill quota reached', 'published 0'))
        self.attempt('2026-12-02T21:05', ('backfill quota reached', 'published 0'))
        self.attempt('2026-12-02T21:10', ('complete', 'published 10'))
        nights.observe(self.config, stamp('2026-12-03T19:00'))
        nights.observe(self.config, stamp('2026-12-08T09:00'))
        actual = [item for item in self.notices(NIGHT) if item[2]]
        self.assertEqual([row[0] for row in actual], ['2026-12-01 incomplete', '2026-12-02 incomplete', '2026-12-02 complete'])
        self.assertIn('published 0', actual[1][1])

    def test_offline_backfill_each_missed_night_and_after_midnight(self):
        nights.observe(self.config, stamp('2026-12-01T20:00'))
        nights.observe(self.config, stamp('2026-12-04T00:05'))
        nights.observe(self.config, stamp('2026-12-04T00:12'))
        nights.observe(self.config, stamp('2026-12-04T00:22'))
        self.assertEqual([row[0] for row in self.notices(NIGHT)],
                         [f'2026-12-0{day} window missed' for day in (1, 2, 3)])

    def test_completion_before_observer_recovers_preserves_overdue_nights(self):
        nights.observe(self.config, stamp('2026-12-01T23:20'))
        self.attempt('2026-12-04T21:00', ('complete', 'published remaining inputs'))
        nights.observe(self.config, stamp('2026-12-05T00:20'))
        self.assertEqual({row[0] for row in self.notices(NIGHT) if row[2]}, {'2026-12-04 complete', *(
            f'2026-12-0{day} window missed' for day in (1, 2, 3))})

    def test_forced_stop_deduplicates_and_pending_without_download_reports(self):
        self.attempt('2026-12-01T21:00', ('deadline deferred', 'no download started'))
        moment = stamp('2026-12-02T21:00')
        nights.begin(moment, moment + 11400, [self.night_job], 'nightly')
        self.assertTrue(nights.interrupted(moment, 'force stop recorded'))
        self.assertTrue(nights.interrupted(moment, 'force stop recorded again'))
        self.assertEqual(len(self.notices(NIGHT)), 2)
        self.assertIn('no download started', self.notices(NIGHT)[0][1])

    def test_manual_before_window_does_not_claim_the_night(self):
        midday = stamp('2026-12-01T12:00')
        self.assertFalse(nights.begin(midday, midday + 11400, [self.night_job], 'manual', manual=True))
        self.attempt('2026-12-01T21:00', ('backfill quota reached', 'published 0'))
        [(status, detail, _smtp, _log)] = self.notices(NIGHT)
        self.assertEqual(status, '2026-12-01 incomplete')
        self.assertIn('published 0', detail)

    def test_multiple_nightly_jobs_share_one_result(self):
        slot = stamp('2026-12-01T21:00')
        jobs = [self.night_job, work.Job('another_backfill', 'history_v1', '')]
        nights.begin(slot, slot + 11400, jobs, 'night')
        execute = Mock(side_effect=[('complete', 'published 6'), ('complete', 'published 7')])
        work.run_work(NIGHT, jobs, execute, Mock(), night=slot)
        smtp = [row for row in self.notices(NIGHT) if row[2]]
        self.assertEqual(len(smtp), 1)
        self.assertEqual(smtp[0][0], '2026-12-01 complete')
        self.assertIn('published 6', smtp[0][1])
        self.assertIn('published 7', smtp[0][1])

    def test_completed_legacy_night_is_archive_only_and_disabled_windows_stay_quiet(self):
        self.attempt('2026-12-01T21:00', ('complete', 'no work, all historical gaps resolved'))
        self.config['tasks'][NIGHT]['enabled'] = False
        nights.observe(self.config, stamp('2026-12-02T10:00'))
        nights.observe(self.config, stamp('2026-12-08T10:00'))
        self.assertEqual([row[2] for row in self.notices(NIGHT)], [0])

    @staticmethod
    def job(ranges=None, revision='v1', handler='src.example:run', with_stage=True):
        contracts = {'values': work.StageContract(revision=revision, after=[]),
                     'stats': work.StageContract(revision='v1', after=['values']),
                     'unrelated': work.StageContract(revision='v1', after=[])} if with_stage else {}
        return work.Job('example', 'v1', handler, (), contracts, ranges or [])

    def test_semantic_changes_and_date_extension_reuse_old_slices(self):
        original = self.job([[20261130, 20261202]])
        stages.reconcile([original], 1, 'base')
        relocated = self.job(original.ranges, handler='src.relocated:run')
        stages.reconcile([relocated], 1, 'refactor')
        self.assertFalse(self.notices(control.TASK))
        extended = self.job([[20261130, 20261204]])
        stages.reconcile([extended], 1, 'more-dates')
        reports = stages.StageReports()
        with reports.capture():
            reports.job = extended
            self.assertEqual(reports.work_scopes(extended), [None, [20261130, 20261202], [20261203, 20261204]])
            before = [reports.namespace(name, 'v1') for name in ('values', 'stats', 'unrelated')]
        changed = self.job(extended.ranges, revision='v2')
        stages.reconcile([changed], 1, 'fix')
        with reports.capture():
            reports.job = changed
            after = [reports.namespace(name, 'v1') for name in ('values', 'stats', 'unrelated')]
        self.assertNotEqual(before[:2], after[:2])
        self.assertEqual(before[2], after[2])
        stages.reconcile([extended], 1, 'rollback')
        with reports.capture():
            reports.job = extended
            self.assertNotIn(reports.namespace('values', 'v1'), (before[0], after[0]))
        stages.reconcile([], 2, 'remove')
        self.assertEqual([r[0] for r in self.notices(control.TASK)], ['worklist changed'] * 4)
        self.assertIn('example: removed', self.notices(control.TASK)[-1][1])

    def test_contraction_reuses_completed_stage_and_partial_item_receipts(self):
        from src.automation.nightly_factor_repair import Repair

        original = self.job([[20261101, 20261130]])
        stages.reconcile([original], 1, 'first')
        guard = control.Checkpoint()
        reports = stages.StageReports()
        reports.job = original
        reports.scope = [20261101, 20261130]
        guard.stage_reports = reports
        with closing(work._db()) as db, reports.capture():
            old_prefix = reports.namespace('values', 'v1')
            Repair(db, guard, 0, revision=old_prefix, scoped=True).mark('values', 'input/20261110')
            reports.run_stage(Mock(), 'unrelated', 'unrelated', 'v1', lambda: False, lambda: True)
        shortened = self.job([[20261110, 20261125]])
        stages.reconcile([shortened], 1, 'shortened')
        reports.job = shortened
        reports.scope = [20261110, 20261125]
        with closing(work._db()) as db, reports.capture():
            new_prefix = reports.namespace('values', 'v1')
            self.assertNotEqual(new_prefix, old_prefix)
            reuse = stages.receipt_revisions(guard, 'v1', contract='values')
            ledger = Repair(db, guard, 0, revision=new_prefix, scoped=True, prior_revisions=reuse)
            self.assertTrue(ledger.read('values', 'input/20261110'))
            self.assertIsNone(ledger.read('values', 'complete'))
            execute = Mock()
            reports.run_stage(Mock(), 'unrelated', 'unrelated', 'v1', lambda: False, execute)
            execute.assert_not_called()

    def test_declared_stage_dependency_prevents_early_publication(self):
        job = self.job()
        stages.reconcile([job], 1, 'base')
        reports = stages.StageReports()
        reports.job = job
        guard = control.Checkpoint()
        guard.stage_reports = reports
        with reports.capture():
            publish = Mock(return_value=True)
            with self.assertRaisesRegex(ValueError, 'before dependency stages values'):
                stages.stage(guard, 'stats', 'stats', 'v1', lambda: False, publish)
            publish.assert_not_called()
            with patch.object(control.Checkpoint, '__call__'):
                stages.stage(guard, 'values', 'values', 'v1', lambda: True, Mock())
                stages.stage(guard, 'stats', 'stats', 'v1', lambda: False, publish)
            publish.assert_called_once()

    def test_contracted_statistics_batch_only_writes_missing_dates(self):
        from src.automation import nightly_factor_repair as formulas
        from src.proj import Dates

        day1, day2, day3, day4 = (20261109, 20261110, 20261111, 20261112)
        factor = Mock(factor_name='example', db_key='example')
        factor.stats_stored_dates.return_value = {'daily': Dates([day1, day2, day3, day4])}
        with closing(work._db()) as db:
            old = formulas.Repair(db, Mock(), 0, revision='original', scoped=True)
            old.mark('stats-plan', 'example', {'daily': [day1, day2, day4]})
            old.mark('stats', f'example/daily/{day1}-{day4}')
            current = formulas.Repair(db, Mock(), 0, revision='narrower', scoped=True, prior_revisions=('original',))
            with patch.object(formulas.DB, 'path', return_value=self.root / 'stats'):
                formulas._stats(current, [factor], {'example': [day2, day3]})
            self.assertEqual(factor.update_periodic_stats.call_args.args, ('daily', [day3]))
            self.assertTrue(current.read('stats', f'example/daily/{day2}-{day3}'))

    def test_holding_downstream_revision_runs_with_identical_values(self):
        from src.automation.maintenance_jobs import holding
        from src.automation.nightly_factor_repair import Repair

        name = 'holding_top_addnum'
        declarations = {
            'values': work.StageContract(revision='v1', after=[]),
            'stats': work.StageContract(revision='v2', after=['values']),
            'blocks': work.StageContract(revision='v1', after=['stats']),
        }
        job = work.Job('fund_holding_repair', holding.REVISION, '', (), declarations, [])
        stages.reconcile([job], 1, 'stats-changed')
        guard = control.Checkpoint()
        reports = stages.StageReports()
        reports.job = job
        guard.stage_reports = reports
        factor = Mock(factor_name=name)
        day = 20261125
        with (closing(work._db()) as db, reports.capture(),
              patch.object(holding.holding, '__all__', [name]),
              patch.object(holding.FactorCalculator, 'get', return_value=factor),
              patch.object(holding, '_stats') as stats,
              patch.object(holding, 'rebuild_block', return_value=True) as publish,
              patch.object(control.Checkpoint, '__call__')):
            repair = Repair(db, guard, 0, revision=holding.REVISION)
            repair.mark('run', 'manifest', {'values': [[day, [name]]], 'start': day, 'end': day, 'blocks': ['fit']})
            repair.mark('values', 'complete')
            with db:
                db.execute('INSERT INTO checkpoints VALUES (?,?,?)', ('values', f'{name}/{day}', '"checked"'))
            self.assertEqual(holding._execute(repair, guard), ('complete', 'checked=1, changed=0, filled=0'))
            factor.assert_not_called()
            self.assertEqual(stats.call_args.args[-1], {name: [day]})
            self.assertEqual(publish.call_args.args[2:4], ('fit', 'holding'))

    def test_minute_production_review_receipt_is_recovered_after_crash(self):
        from src.data.download.other_source.rcquant import sec_minute_downstream as downstream

        contracts = {'production_review': work.StageContract(revision='v1', after=[])}
        task = work.Job('minute_downstream', 'historical_minutes_v1', '', (), contracts, [])
        stages.reconcile([task], 1, 'base')
        reports = stages.StageReports()
        reports.job = task
        guard = control.Checkpoint()
        guard.stage_reports = reports
        receipts = {}
        migration = Mock(guard=guard, read=Mock(side_effect=lambda key, item: receipts.get((key, item))))

        def mark(key, item, value=True):
            receipts[key, item] = value
            if item == 'complete_v2':
                raise control.MaintenanceYield('Git update')

        migration.mark.side_effect = mark
        group = {'minute factors': [Mock(factor_name='example')]}
        bounds = [20261130, 20261201]
        with (patch.object(downstream, '_factor_groups', return_value=group),
              patch.object(downstream, '_review_production', return_value={'verified': True}) as review,
              patch.object(control.Checkpoint, '__call__')):
            with self.assertRaises(control.MaintenanceYield), reports.capture():
                downstream.rebuild_minute_consumers(migration, bounds)
            with reports.capture():
                self.assertTrue(downstream.rebuild_minute_consumers(migration, bounds))
            review.assert_called_once()
        self.assertEqual([row[0] for row in self.notices(control.TASK)], ['stage complete'])

    def test_restart_between_receipt_and_notice_recovers_one_sealed_log(self):
        job = self.job()
        stages.reconcile([job], 1, 'base')
        done = False

        def publish():
            nonlocal done
            from src.proj import Logger

            Logger.info('only the first segment', vb_level=0)
            done = True
            raise control.MaintenanceYield('Git update')

        reports = stages.StageReports()
        reports.job = job
        with self.assertRaises(control.MaintenanceYield), reports.capture():
            reports.run_stage(Mock(), 'values', 'values', 'v1', lambda: done, publish)
        self.assertFalse(self.notices(control.TASK))
        reports = stages.StageReports()
        reports.job = job
        with reports.capture():
            from src.proj import Logger

            forbidden = Mock(side_effect=AssertionError('durable receipt must be reused'))
            reports.run_stage(Mock(), 'values', 'values', 'v1', lambda: done, forbidden)
            Logger.info('only the second segment', vb_level=0)
            work.run_work(control.TASK, [job], Mock(return_value=('complete', 'changed=2')), Mock(), stages=reports)
        [(status, detail, smtp, segment)] = self.notices(control.TASK)
        self.assertEqual((status, smtp), ('stage and worklist complete', 1))
        self.assertIn('changed=2', detail)
        sealed = (reports.folder / segment).read_text()
        self.assertIn('only the first segment', sealed)
        self.assertNotIn('only the second segment', sealed)
        self.assertEqual(control.snapshot(self.root)[control.TASK]['notices'][0]['log'], sealed)

    def test_24_hour_report_requires_durable_progress_across_runs(self):
        job = self.job()
        stages.reconcile([job], 1, 'base')

        def run(now, count):
            reports = stages.StageReports()
            reports.job = job

            def pending():
                reports.progress(count, f'{count} persisted')
                return False

            with patch.object(stages.time, 'time', return_value=now), reports.capture():
                reports.run_stage(Mock(), 'values', 'values', 'v1', lambda: False, pending)

        run(100, 0)
        run(100 + stages.DAY, 0)
        self.assertFalse(self.notices(control.TASK))
        run(101 + stages.DAY, 17)
        run(101 + stages.DAY * 2, 17)
        self.assertEqual([r[0] for r in self.notices(control.TASK)], ['stage progress'])
        run(102 + stages.DAY * 2, 18)
        self.assertEqual([r[0] for r in self.notices(control.TASK)], ['stage progress', 'stage progress'])

    def test_future_ledger_schema_fails_before_business_state_changes(self):
        with closing(work._db()) as db, db:
            db.execute('INSERT INTO continuous_manifest VALUES (1,?)', (json.dumps({'schema': 99}),))
        with self.assertRaisesRegex(ValueError, 'Unsupported.*schema'):
            stages.reconcile([self.job()], 1, 'older-reader')
        self.assertFalse(self.notices(control.TASK))

    def test_mail_retry_reuses_id_and_archived_log(self):
        from src.automation.artifact_exchange import mail_spool
        from src.proj.util.web.emailer import Email

        job = self.job()
        stages.reconcile([job], 1, 'base')
        reports = stages.StageReports()
        reports.job = job
        with reports.capture():
            reports.run_stage(Mock(), 'values', 'values', 'v1', lambda: False, lambda: True)
        sender = Mock(side_effect=[False, True])
        from src.proj import MACHINE

        with (patch.object(MACHINE, 'emailable', True),
              patch.object(mail_spool, 'retain', return_value='retained') as retain,
              patch.object(Email, 'message'), patch.object(work.time, 'time', return_value=4e9)):
            self.assertFalse(work.deliver(sender))
            self.assertTrue(work.deliver(sender))
        self.assertEqual(sender.call_args_list[0], sender.call_args_list[1])
        self.assertEqual(retain.call_args_list[0].kwargs['notification_id'],
                         retain.call_args_list[1].kwargs['notification_id'])
        self.assertEqual(sender.call_args.kwargs['attachments'][0].parent, reports.folder)
