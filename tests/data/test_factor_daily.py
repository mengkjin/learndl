"""Exercise isolated daily price trials, aged investigations and durable notification retries."""
from __future__ import annotations

from email.message import EmailMessage
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.data.download.tushare import factor_daily as daily, factor_review as review
from src.data.util.prices import adjusted, quality, trial
from src.proj.util.web.mail_notifications import retain, retained_attachment
from tests.data.test_factor_review import finding, quotes

__all__ = []

DAY = 20261106
NEXT = 20261109


def _prices(price: float) -> pd.DataFrame:
    return pd.DataFrame(dict(secid=[600610], **{k: [price] for k in adjusted.PRICE_COLS}))


class DailyTrialTest(TestCase):
    def setUp(self):
        base = Path(self.enterContext(TemporaryDirectory()))
        self.root = base / 'adjfactor_governance'
        self.enterContext(patch.object(daily.PATH, 'rslt_custom', base))
        self.enterContext(patch.object(daily.MACHINE, 'platform_server', True))
        self.enterContext(patch.object(daily.DB, 'save', side_effect=AssertionError))
        self.enterContext(patch.object(adjusted, 'atomic_frame', side_effect=AssertionError))
        self.warn = self.enterContext(patch.object(daily.Logger, 'warning'))
        self.conclude = self.enterContext(patch.object(daily.Logger, 'conclude'))
        self.attach = self.enterContext(patch.object(daily.Proj.email_attachments, 'append'))
        self.ts = self.enterContext(patch.object(review, 'TS'))
        self.ts.api.adj_factor.return_value = pd.DataFrame(dict(
            ts_code='600610.SH', trade_date=['20261106', '20261105', '20261104'], adj_factor=72.136))
        self.enterContext(patch.object(review.time, 'sleep'))
        self.enterContext(patch.object(review, '_listing', return_value=20200101))
        self.enterContext(patch.object(daily, '_listing', return_value=20200101))
        q = quotes()
        self.q = q.assign(open=q.close, high=q.close, low=q.close, vwap=q.close, raw=600610)
        self.enterContext(patch.object(review, '_quotes', return_value=self.q))
        self.trials = self.enterContext(patch.object(daily, 'price_trials', return_value=[]))
        self.retained = Mock(return_value=True)

    def run_daily(self, target=DAY, rows=None, failures=None, task='task-a'):
        daily.daily_adjustments(target, rows if rows is not None else {DAY: [finding()]},
                                failures=failures or {}, notification_id=task, retained=self.retained)

    def report(self):
        return json.loads(self.attach.call_args.args[0].read_bytes())

    def ledger(self):
        return json.loads((self.root / 'daily/state.json').read_bytes())

    def test_silent_when_clean_and_no_actions_off_server(self):
        self.run_daily(rows={DAY: []})
        self.assertFalse((self.root / 'daily/state.json').exists())
        with patch.object(daily.MACHINE, 'platform_server', False):
            self.run_daily()
        self.attach.assert_not_called()
        self.conclude.assert_not_called()
        self.ts.api.adj_factor.assert_not_called()
        self.warn.assert_not_called()

    def test_full_repricing_successor_and_no_repeated_notification(self):
        self.run_daily()
        self.assertEqual(self.attach.call_args.kwargs['filename'], f'adjfactor-daily-{DAY}.json')
        report = self.report()
        self.assertEqual(report['waiting'], 1)
        event = report['events'][-1]['detail']
        self.assertEqual(event['pattern'], 'historical')
        self.assertEqual(event['trial_rows'], 3)
        self.assertAlmostEqual(event['last_fresh_close'], 6.77 * 72.136)
        self.assertIn('仅改当天', report['changes'][-1])
        path = (self.root / event['evidence']).parent / event['trial']
        self.assertEqual(sha256(path.read_bytes()).hexdigest(), path.stem)
        candidate = pd.read_csv(path)
        self.assertAlmostEqual(candidate.fresh_vwap.iloc[0], 6.65 * 72.136)
        self.assertAlmostEqual(candidate.effective_vwap.iloc[0], 6.65 * 79.35)
        self.run_daily(task='task-b')
        self.attach.assert_called_once()
        self.ts.api.adj_factor.assert_called_once()
        next_day = _prices(6.77).assign(volume=1., status=1., adjfactor=72.136, pctchange=0.)
        with patch.object(daily.DB, 'load', return_value=next_day):
            self.run_daily(NEXT, rows={NEXT: []}, task='task-c')
        self.assertEqual(self.report()['waiting'], 0)
        self.assertAlmostEqual(self.report()['events'][0]['detail']['successor']['gap_pp'], 0.)
        self.assertIn(f'quote/{DAY}/600610', self.ledger()['cases'])
        self.run_daily(NEXT, rows={}, task='task-d')
        self.assertEqual(self.attach.call_count, 2)
        self.ts.api.adj_factor.assert_called_once()

    def test_mail_failure_and_retry_keep_original_observation(self):
        self.attach.side_effect = OSError('failed')
        self.run_daily()
        ledger = self.ledger()
        digest, = ledger['mail']
        self.assertEqual(len(ledger['mail'][digest]['events']), 2)
        self.attach.side_effect = None
        self.retained.return_value = False
        self.run_daily(task='task-b')
        self.retained.assert_called_once_with('task-a', digest)
        self.assertEqual(self.report()['events'], ledger['mail'][digest]['events'])
        self.assertEqual(self.ledger()['mail'][digest]['id'], 'task-b')
        self.retained.return_value = True
        self.run_daily(task='task-c')
        self.assertFalse(self.ledger()['pending'])
        self.assertEqual(self.attach.call_count, 2)
        self.ts.api.adj_factor.assert_called_once()

    def test_ambiguous_retention_does_not_drop_new_data(self):
        self.run_daily()
        self.retained.side_effect = ValueError('bad retained bytes')
        self.run_daily(rows={}, failures={DAY: ['limit/ValueError']})
        self.assertEqual(len(self.ledger()['mail']), 2)
        self.assertEqual(self.report()['events'][0]['key'], f'check/{DAY}')
        self.retained.side_effect = None
        self.run_daily(rows={DAY: []})
        self.assertFalse(any(e.get('status') == '新增' for e in self.report()['events']))
        self.assertTrue(any(e['status'] == '原日期复查已通过' for e in self.report()['events']))

    def test_failed_fetch_three_times_not_resolved_by_quiet_day(self):
        self.ts.api.adj_factor.side_effect = OSError
        self.run_daily()
        for _ in range(3):
            self.run_daily(rows={})
        self.assertEqual(self.ts.api.adj_factor.call_count, 3)
        self.assertIn('三次', self.report()['changes'][-1])
        self.assertIn(f'history/quote/{DAY}/600610', self.ledger()['cases'])
        self.assertFalse(self.ledger()['watch'])
        self.assertEqual(self.attach.call_count, 2)

    def test_incomplete_history_never_fabricates_vendor_prices(self):
        self.ts.api.adj_factor.return_value = self.ts.api.adj_factor.return_value.iloc[:2]
        self.run_daily()
        last = self.report()['events'][-1]['detail']
        self.assertEqual(last['pattern'], 'incomplete')
        self.assertIsNone(last['trial'])
        self.assertIn('不全', last['status'])

    def test_deferred_history_finishes_without_new_alert(self):
        with patch.object(review, '_LIMIT', 0):
            self.run_daily()
        self.assertEqual(self.report()['waiting'], 1)
        self.ts.api.adj_factor.assert_not_called()
        self.run_daily(rows={})
        self.assertEqual(self.report()['events'][-1]['detail']['historical_rows'], 2)
        self.assertEqual(self.attach.call_count, 2)

    def test_price_only_difference_is_rebuilt_and_checked_on_original_day(self):
        delta = trial._delta(DAY, _prices(10.), _prices(10.).assign(vwap=3.), _prices(10.))
        self.trials.return_value = [trial.PriceTrial(DAY, delta)]
        self.run_daily(rows={DAY: []})
        event = self.report()['events'][0]['detail']
        self.assertEqual(event['operations'], {'replace': 1})
        self.assertEqual(pd.read_csv(self.root / event['evidence']).candidate_vwap.iloc[0], 10.)
        self.trials.return_value = [trial.PriceTrial(DAY, pd.DataFrame())]
        self.run_daily(rows={DAY: []})
        self.assertFalse(self.ledger()['cases'])
        self.assertIn('复查已通过', self.report()['changes'][0])
        self.ts.api.adj_factor.assert_not_called()

    def test_error_after_core_download_retries_only_failed_date(self):
        self.run_daily(rows={}, failures={DAY: ['quotes/OSError']})
        self.assertIn('不完整', self.report()['changes'][0])
        with patch.object(daily, 'inspect_date', return_value=[]) as inspect:
            self.run_daily(NEXT, rows={NEXT: []})
            self.run_daily(NEXT, rows={NEXT: []})
        inspect.assert_called_once_with(DAY, failures={})
        self.assertEqual(self.attach.call_count, 2)
        self.assertFalse(self.ledger()['retry'])

    def test_tampered_trial_is_not_reported_as_verified(self):
        self.run_daily()
        event = self.report()['events'][-1]['detail']
        path = (self.root / event['evidence']).parent / event['trial']
        path.write_bytes(b'bad')
        self.run_daily(rows={})
        self.assertIn('失败', self.report()['changes'][0])
        self.assertEqual(self.report()['waiting'], 1)

    def test_mime_archive_confirms_attachment_without_sending(self):
        self.run_daily()
        message = EmailMessage()
        message.set_content('Test report')
        path = self.attach.call_args.args[0]
        message.add_attachment(path.read_bytes(), maintype='application', subtype='json',
                               filename=self.attach.call_args.kwargs['filename'])
        outbox = self.root / 'test-outbox'
        self.assertEqual(retain(outbox, message, notification_id='task-a', smtp=False), 'task-a')
        daily.daily_adjustments(DAY, {DAY: [finding()]}, failures={}, notification_id='task-b',
                                retained=partial(retained_attachment, outbox))
        self.assertFalse(self.ledger()['mail'])
        self.assertFalse(self.ledger()['pending'])
        self.attach.assert_called_once()

    def test_new_break_elsewhere_blocks_whole_version(self):
        self.q.loc[20261104, 'original'] = 158.7
        self.q.loc[20261105, 'pctchange'] = (6.85 / 6.65 / 2 - 1) * 100
        self.run_daily()
        self.assertEqual(self.report()['events'][-1]['detail']['new_deviations'], 1)
        self.assertIn('禁止直接采用', self.report()['changes'][0])

    def test_missing_successor_factor_uses_candidate_anchor(self):
        self.ts.api.adj_factor.return_value = self.ts.api.adj_factor.return_value.assign(adj_factor=79.35)
        self.run_daily()
        next_day = _prices(6.77).assign(volume=1., status=1., adjfactor=np.nan, pctchange=0.)
        with patch.object(daily.DB, 'load', return_value=next_day):
            self.run_daily(NEXT, rows={NEXT: []})
        successor = self.report()['events'][0]['detail']['successor']
        self.assertAlmostEqual(successor['gap_pp'], 0.)
        self.assertTrue(successor['factor_carried'])

    def test_skip_halt_and_never_stitch_new_listing(self):
        self.run_daily()
        halted = _prices(6.77).assign(volume=0., status=0.)
        with patch.object(daily.DB, 'load', return_value=halted):
            self.run_daily(NEXT, rows={NEXT: []})
        self.assertEqual(self.attach.call_count, 1)
        with (patch.object(daily.DB, 'load', return_value=_prices(11.)),
              patch.object(daily, '_listing', return_value=20261110)):
            self.run_daily(20261110, rows={20261110: []})
        successor = self.report()['events'][0]['detail']['successor']
        self.assertIn('禁止衔接', successor['status'])
        self.assertNotIn('gap_pp', successor)

    def test_adopt_unfinished_history_job_from_before_daily_reports(self):
        with patch.object(review, '_LIMIT', 0):
            review.review_history(DAY, {DAY: [finding()]})
        self.assertFalse((self.root / 'daily/state.json').exists())
        self.run_daily(rows={})
        self.assertEqual(self.report()['events'][0]['detail']['historical_rows'], 2)
        self.assertEqual(self.report()['waiting'], 1)
        self.ts.api.adj_factor.assert_called_once()

    def test_overdue_reminder_once_until_history_changes(self):
        with patch.object(review, '_LIMIT', 0):
            self.run_daily()
            self.run_daily(NEXT, rows={})
            self.run_daily(20261110, rows={})
            self.run_daily(20261111, rows={})
        self.assertEqual(self.attach.call_count, 2)
        self.assertIn('至少两个交易日', self.report()['changes'][0])

    def test_changed_same_day_keeps_both_input_versions(self):
        self.run_daily()
        row = finding()
        row['factor'] = 75.
        self.run_daily(rows={DAY: [row]})
        self.assertEqual(len(list(self.root.rglob('summary.json'))), 2)
        self.assertEqual(self.report()['events'][-1]['detail']['alert']['factor'], 75.)

    def test_manual_critical_findings_have_no_vendor_query_without_return_check(self):
        row = finding()
        del row['return_check']
        row['reason'] = 'missing_on_action'
        self.run_daily(rows={DAY: [row]})
        self.assertIn('除权日缺因子', self.report()['changes'][0])
        self.ts.api.adj_factor.assert_not_called()


class PriceTrialTest(TestCase):
    def test_nontrading_gap_uses_only_prior_price_and_no_source_row(self):
        q = quotes().iloc[[0, 2]]
        q = q.assign(open=q.close, high=q.close, low=q.close, vwap=q.close, raw=[300114, 302132])
        detail, _ = review._compare(q, pd.Series(72.136, index=q.index), None)
        frame = trial.vendor_prices(detail, np.array([20261104, 20261105, 20261106]))
        self.assertEqual(frame.carry.tolist(), [False, True, False])
        self.assertTrue(pd.isna(frame.raw.iloc[1]))
        self.assertAlmostEqual(frame.fresh_close.iloc[1], 72.136 * 6.65)
        self.assertAlmostEqual(frame.fresh_return.iloc[1], 0.)

    def test_real_calc_carries_through_halt_and_stops_on_convergence(self):
        desc = pd.DataFrame(dict(secid=[600610, 2], list_dt=[20010101] * 2, delist_dt=[0, 0]))
        def load(db, key, date=None, **kwargs):
            if key == 'description':
                return desc
            if key == 'day':
                sid = 2 if date == 20261105 else 600610
                return _prices(5.).assign(secid=sid, adjfactor=2.)
            if key == 'adjprice':
                if date == 20261103:
                    return _prices(8.)
                bad = _prices(10. if date == DAY else 9.)
                if date != 20261104:
                    return pd.concat([bad, _prices(10.).assign(secid=2)])
                return bad
            raise AssertionError(key)
        with patch.object(trial.DB, 'load', side_effect=load), patch.object(trial.DB, 'save', side_effect=AssertionError):
            results = list(trial.price_trials({20261104}, NEXT))
        self.assertEqual([r.date for r in results], [20261104, 20261105, DAY])
        self.assertEqual([r.error for r in results], ['', '', ''])
        self.assertEqual(results[1].delta.candidate_close.tolist(), [10.])
        self.assertTrue(results[-1].delta.empty)

    def test_unreadable_inputs_appear_in_daily_errors(self):
        with patch.object(quality, 'read_quotes', side_effect=OSError), patch.object(quality.Logger, 'warning'):
            errors: dict[int, list[str]] = {}
            self.assertEqual(quality.inspect_date(DAY, failures=errors), [])
            self.assertEqual(errors, {DAY: ['quotes/OSError']})
