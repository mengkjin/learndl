"""Exercise operator-facing maintenance events without production data or SMTP."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime
from email.message import EmailMessage
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zoneinfo import ZoneInfo

from src.ops import maintenance_nights as nights, maintenance_stages as stages, maintenance_work as work
from src.ops.scheduling import data_maintenance as control

NIGHT = 'nightly_maintenance'
BEIJING = ZoneInfo('Asia/Shanghai')


def stamp(value):
    return datetime.fromisoformat(value).replace(tzinfo=BEIJING).timestamp()


def body_text(message: EmailMessage) -> str:
    part = message.get_body(preferencelist=('plain',))
    assert part is not None
    body = part.get_content()
    assert isinstance(body, str)
    return body


def attachment_bytes(part: EmailMessage) -> bytes:
    payload = part.get_payload(decode=True)
    assert isinstance(payload, bytes)
    return payload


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
        actual = self.notices(NIGHT)
        self.assertEqual([(row[0], row[2]) for row in actual if not row[0].endswith(' no work')], [
            ('2026-12-01 incomplete', 1), ('2026-12-02 incomplete', 1), ('2026-12-02 complete', 0), ('complete', 0)])
        self.assertIn('published 0', actual[1][1])

    def test_empty_scheduled_windows_export_one_quiet_receipt_each(self):
        self.attempt('2026-12-23T21:00', ('complete', 'published remaining work'))
        for when in ('2026-12-24T21:01', '2026-12-25T00:12', '2026-12-25T21:01',
                     '2026-12-26T00:12', '2026-12-26T00:15'):
            nights.observe(self.config, stamp(when))
        with closing(work._db()) as db:
            self.assertEqual(db.execute("SELECT day,run,result,closed FROM maintenance_nights "
                                        "WHERE day IN ('2026-12-24','2026-12-25') ORDER BY day").fetchall(),
                             [('2026-12-24', None, 'skipped', 1), ('2026-12-25', None, 'skipped', 1)])
        notices = control.snapshot(self.root)[NIGHT]['notices']
        self.assertEqual([(row['status'], row['delivery']) for row in notices if row['status'].endswith(' no work')],
                         [('2026-12-25 no work', 'queued'), ('2026-12-24 no work', 'queued')])
        self.assertEqual([row[2] for row in self.notices(NIGHT) if row[0].endswith(' no work')], [0, 0])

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
        self.assertEqual({row[0] for row in self.notices(NIGHT) if row[2]},
                         {f'2026-12-0{day} window missed' for day in (1, 2, 3)})
        self.assertEqual([row[0] for row in self.notices(NIGHT) if not row[2]], ['2026-12-04 complete', 'complete'])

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
        [(status, detail, smtp, _)] = [row for row in self.notices(NIGHT) if row[0] != 'complete']
        self.assertEqual((status, smtp), ('2026-12-01 complete', 0))
        self.assertIn('published 6', detail)
        self.assertIn('published 7', detail)

    def test_completed_legacy_night_is_archive_only_and_disabled_windows_stay_quiet(self):
        self.attempt('2026-12-01T21:00', ('complete', 'no work, all historical gaps resolved'))
        self.config['tasks'][NIGHT]['enabled'] = False
        nights.observe(self.config, stamp('2026-12-02T10:00'))
        nights.observe(self.config, stamp('2026-12-02T22:00'))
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
        from src.ops.nightly_factor_repair import Repair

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

    def test_local_handoff_preserves_independent_descendant_namespaces(self):
        original = self.job(revision='v2')
        child = work.Job('child', 'v1', 'src.example:run', (original.identity,),
                         {'values': work.StageContract(revision='v1', after=[]),
                          'stats': work.StageContract(revision='v1', after=['values'])})
        parent_stages = original.stages or {}
        previous = original._replace(stages={**parent_stages, 'removed': work.StageContract(revision='v1', after=[])})
        stages.reconcile([previous, child], 1, 'before-stage-removal')
        stages.reconcile([original, child], 1, 'old')
        reports = stages.StageReports()
        with reports.capture():
            reports.job = child
            # Record the parent identity exactly as it was resolved before adding local-only stages.
            removed_epochs = reports.epochs[original.identity]
            self.assertIn('removed', removed_epochs)
            reports.parents = {original.identity: [original.revision, original.stages, removed_epochs]}
            values, stats = [reports.namespace(name, 'v1') for name in ('values', 'stats')]
        upgraded = original._replace(stages={**parent_stages, 'handoff': work.StageContract(
            revision='v1', after=['values'], local_only=True)})
        consumer = child._replace(stages={**(child.stages or {}), 'stats': work.StageContract(
            revision='v2', after=['values'])})
        stages.reconcile([upgraded, consumer], 1, 'new')
        with reports.capture():
            reports.job = consumer
            reports.parents = reports.dependency_contract(consumer, {upgraded.identity: upgraded})
            self.assertEqual(reports.namespace('values', 'v1'), values)
            self.assertNotEqual(reports.namespace('stats', 'v1'), stats)

    def test_contracted_statistics_batch_only_writes_missing_dates(self):
        from src.ops import nightly_factor_repair as formulas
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
        from src.ops.maintenance_jobs import holding
        from src.ops.nightly_factor_repair import Repair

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
        self.assertEqual((status, smtp), ('stage and worklist complete', 0))
        self.assertIn('changed=2', detail)
        sealed = (reports.folder / segment).read_text()
        self.assertIn('only the first segment', sealed)
        self.assertNotIn('only the second segment', sealed)
        self.assertEqual(control.snapshot(self.root)[control.TASK]['notices'][0]['log'], sealed)

    def test_conflicts_survive_pause_progress_and_notice_truncation(self):
        job = self.job()
        stages.reconcile([job], 1, 'base')
        prefix = 'Financial PIT conflict income/ebit secid=920799 end=20200331 ann='
        reports = stages.StageReports()
        with reports.capture():
            reports._record(prefix + "20200501 candidates=('1', 'null')\n")
        reports = stages.StageReports()
        with reports.capture():
            reports._record(prefix + "20200501 candidates=('1', 'null')\n")
            reports._record(prefix + "20200501 candidates=('1', '2')\n")
            reports._record(prefix + "20200502\n")
            reports._record(prefix + "20200502 candidates=('1', '2')\n")
            reports._record('x' * 13000)
            active = control.snapshot(self.root)[control.TASK]['financial_conflicts']
            self.assertIn('distinct=2, securities=1, warnings=5, candidate changes=1', active)
            with closing(work._db()) as db, db:
                reports.seal(db, 'stage progress', '12/100', 'test')
            reports.rotate()
            state = control.snapshot(self.root)[control.TASK]
            self.assertNotIn('financial_conflicts', state)
            self.assertNotIn('conflict', state['notices'][0]['log'])
            self.assertIn('income/ebit=2', state['notices'][0]['detail'])
            self.assertIn('12/100', state['notices'][0]['detail'])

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

    def mail_messages(self, sender):
        from email import policy
        from email.parser import BytesParser
        from src.proj import MACHINE, PATH
        from src.proj.util.web.emailer import Email

        with (patch.object(MACHINE, 'emailable', True), patch.object(PATH, 'email_outbox', self.root / 'outbox'),
              patch.object(Email, 'sender', 'sender@example.test'),
              patch.object(work.time, 'time', return_value=4e9)):
            result = work.deliver(sender)
        return result, [BytesParser(policy=policy.default).parsebytes(call.args[0].as_bytes())
                        for call in sender.call_args_list]

    def test_mail_retry_reuses_id_and_archived_html(self):
        from src.proj import Logger

        job = self.job()
        stages.reconcile([job], 1, 'base')
        reports = stages.StageReports()
        reports.job = job

        def execute():
            Logger.stdout('Completed values <literal> & verified at $HOME')
            reports._record('Financial PIT conflict income/ebit secid=920799 end=20200331 ann=20200501\n')
            reports.progress(4, '4 factor values verified')
            return True

        with reports.capture():
            reports.run_stage(Mock(), 'values', 'values', 'v1', lambda: False, execute)
            Logger.stdout('Only the next segment')
        sender = Mock(side_effect=[False, True])
        self.assertFalse(self.mail_messages(sender)[0])
        (reports.folder / self.notices(control.TASK)[0][3]).unlink()
        delivered, messages = self.mail_messages(sender)
        self.assertTrue(delivered)
        self.assertEqual(sender.call_args_list[0].kwargs, sender.call_args_list[1].kwargs)
        files = [next(message.iter_attachments()) for message in messages]
        self.assertTrue((files[0].get_filename() or '').endswith('.html'))
        self.assertEqual(attachment_bytes(files[0]), attachment_bytes(files[1]))
        report = attachment_bytes(files[0]).decode()
        self.assertIn('class="output-table"', report)
        self.assertIn('Completed values &lt;literal&gt; &amp; verified at $HOME', report)
        self.assertNotIn('Only the next segment', report)
        body = body_text(messages[0])
        self.assertIn('Financial PIT conflicts', body)
        self.assertIn('Key results', body)
        self.assertIn('Durable work units recorded: 4', body)
        self.assertIn('4 factor values verified', body)

    def test_routine_maintenance_preserves_html_without_smtp(self):
        from src.ops.artifact_exchange.mail_spool import retained_message

        self.attempt('2026-12-01T21:00', ('complete', 'published 6'))
        with closing(work._db()) as db, db:
            for status in ('stage complete', 'worklist changed', 'stage progress'):
                work._event(db, control.TASK, status, 'verified', True, status)
            work._event(db, control.TASK, 'worklist changed', 'Financial PIT conflict scan unavailable.',
                        True, 'scan')
        ok, [alert] = self.mail_messages(Mock(return_value=True))
        self.assertTrue(ok)
        self.assertIn('scan unavailable', body_text(alert))
        with closing(work._db()) as db:
            archived = db.execute('SELECT id FROM notices WHERE sent=-1 AND smtp=0').fetchall()
        self.assertEqual(len(archived), 5)  # Includes the separate worklist completion.
        for identity, in archived:
            message = retained_message(self.root / 'outbox', identity)
            self.assertIsNotNone(message)
            assert isinstance(message, EmailMessage)
            self.assertTrue(attachment_bytes(next(message.iter_attachments())))

    def test_nightly_result_includes_key_counts_and_html_console(self):
        from src.ops.maintenance_logs import capture_night
        from src.proj import Logger
        from src.proj.util.catcher import HtmlCatcher

        slot = stamp('2026-12-05T21:00')
        nights.begin(slot, slot + 11400, [self.night_job], 'managed')
        folder = self.root / 'data-maintenance' / 'segments'
        catcher = HtmlCatcher(title='Native nightly report', category=NIGHT)
        catcher.set_export_files(None)
        with catcher, capture_night(folder, 'managed', manual=False) as capture:
            Logger.info('First nightly download: 20220803 cb', vb_level=0)
            work.run_work(NIGHT, [self.night_job], Mock(return_value=('quota deferred', 'published cb=136')),
                          Mock(), night=slot, night_capture=capture)
        delivered, [message] = self.mail_messages(Mock(return_value=True))
        self.assertTrue(delivered)
        body = body_text(message)
        self.assertIn('Nightly schedule', body)
        self.assertIn('published cb=136', body)
        self.assertIn('Pending: rcquant_alt_minutes', body)
        [attachment] = message.iter_attachments()
        self.assertTrue((attachment.get_filename() or '').endswith('.html'))
        report = attachment_bytes(attachment)
        self.assertEqual(report, (folder / capture.segment).with_suffix('.html').read_bytes())
        self.assertIn(b'class="output-table"', report)
        self.assertIn(b'First nightly download: 20220803 cb', report)
        self.assertIn(b'STDERR', report)

    def test_interrupted_night_uses_captured_output_and_missed_night_uses_summary(self):
        from src.ops.maintenance_logs import capture_night
        from src.proj import Logger

        slot = stamp('2026-12-05T21:00')
        nights.observe(self.config, slot - 300)
        nights.begin(slot, slot + 11400, [self.night_job], 'managed')
        with capture_night(self.root / 'data-maintenance' / 'segments', 'managed', manual=False):
            Logger.stdout('Log before interruption')
        nights.begin(slot, slot + 11400, [self.night_job], 'new-attempt')
        self.assertTrue(nights.interrupted(slot, 'Terminated by supervisor', run_id='managed'))
        nights.observe(self.config, stamp('2026-12-07T01:00'))
        delivered, messages = self.mail_messages(Mock(return_value=True))
        self.assertTrue(delivered)
        self.assertEqual(len(messages), 2)
        self.assertIn(b'Log before interruption', attachment_bytes(next(messages[0].iter_attachments())))
        missed = attachment_bytes(next(messages[1].iter_attachments()))
        self.assertIn(b'class="output-table"', missed)
        self.assertIn(b'No execution log was recorded', missed)

    def test_already_archived_notice_keeps_legacy_retry_payload(self):
        from hashlib import sha256
        from src.ops.artifact_exchange.mail_spool import retain
        from src.proj.util.web.emailer import Email

        key = 'legacy'
        identity = sha256(f'{NIGHT}:{key}'.encode()).hexdigest()
        with closing(work._db()) as db, db:
            work._event(db, NIGHT, 'incomplete', 'new body would differ', True, key)
        legacy = Email.message('Old result', 'Old body', local_only=True)
        self.assertTrue(retain(self.root / 'outbox', legacy, notification_id=identity, task=NIGHT))
        delivered, [message] = self.mail_messages(Mock(return_value=True))
        self.assertTrue(delivered)
        self.assertEqual(list(message.iter_attachments()), [])
        self.assertIn('Old body', body_text(message))

    def test_continuous_timeout_attaches_available_crash_log(self):
        log = self.root / 'crash-protector.md'
        log.write_text('Last worker line before timeout', encoding='utf-8')
        work.timeout({'id': 'test-timeout', 'maintenance_head': 'old', 'started_at': 1000},
                     {'stage': 'values'}, crash_logs=[log])
        delivered, [message] = self.mail_messages(Mock(return_value=True))
        self.assertTrue(delivered)
        self.assertIn('Last checkpoint', body_text(message))
        self.assertIn(b'Last worker line before timeout', attachment_bytes(next(message.iter_attachments())))
