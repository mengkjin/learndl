"""Test original disclosures, daily catchup and historical receipts."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from src.data.download.tushare.basic import financial_history as history, financial_versions as versions
from src.data.download.tushare.task.t02_fina import FinaIndicator, IncomeStatement
from src.data.loader.financial_data import _select_pit_rows
from src.ops.maintenance_jobs import financial_filings as job
from src.proj import Base, DB, PATH, Save
from src.proj.db import Load
from src.proj.db.io.vendor_versions import legacy_rows, observed_rows

__all__ = []


def _filing(day='20230630', kind='1', value=178604377.70):
    return pd.DataFrame([dict(ts_code='000976.SZ', end_date='20200630', ann_date='20200831',
                              f_ann_date=day, report_type=kind, comp_type='1', update_flag=str(int(kind == '1')),
                              revenue=834043831.05, total_profit=229952295.12, rd_exp=0., n_income_attr_p=value)])


def _original():
    return _filing('20200831', '5', 171760495.37).assign(total_profit=220244830.13)


class VersionsTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.cursor = self.root / 'cursor.json'
        self.current = _filing()
        self.original = _original()
        self.calls = []
        self.table = Mock()
        self.path = self.root / 'period.feather'
        self.table.path_exact.return_value = self.path

    def request(self, offset, limit, **kw):
        self.calls.append(kw)
        if 'f_ann_date' in kw:
            frame = self.current.loc[self.current.f_ann_date.eq(kw['f_ann_date'])]
        else:
            self.assertEqual(kw['period'], '20200630')
            frame = self.original if kw.get('report_type') == '5' else self.current
        return frame.iloc[offset:offset + limit].copy()

    def refresh(self, cutoff=20230630):
        return versions.refresh_disclosures('income', cutoff, self.request, cursor=self.cursor)

    def test_indicator_discovery_keeps_all_versions_and_archives_the_displaced_rows(self):
        first = pd.DataFrame([dict(ts_code='300600.SZ', ann_date='20250825', end_date='20250630',
                                   update_flag='1', eps=1., fcfe=None, fcff=3.)])
        revised = pd.concat([first.assign(ann_date='20261030', eps=2.),
                             first.assign(ann_date='20261030', eps=None)], ignore_index=True)
        other = first.assign(ts_code='300601.SZ', eps=9.)
        Save.df(pd.concat([first, other], ignore_index=True).assign(secid=[300600, 300601]), self.path)
        fresh = pd.concat([revised, other.assign(eps=8.)], ignore_index=True)
        calls = []

        def request(offset, limit, **kw):
            calls.append(kw)
            if 'ann_date' in kw:
                rows = revised.loc[revised.ann_date.eq(kw['ann_date'])]
            else:
                self.assertEqual(kw, {'period': '20250630'})
                rows = fresh
            return rows.iloc[offset:offset + limit].copy()

        def save(df, *args, **kwargs):
            return Save.df(df, self.path)

        with (patch.object(DB, 'DBPath', return_value=self.table), patch.object(DB, 'load', return_value=pd.DataFrame()),
              patch.object(history, '_root', return_value=self.root), patch.object(DB, 'save', side_effect=save) as publish):
            self.assertEqual(versions.refresh_disclosures('indicator', 20261030, request, cursor=self.cursor), 1)
            self.assertEqual(PATH.read_json(self.cursor), {'through': 20261030})
            publish.assert_not_called()
            self.assertEqual(Load.df(self.path).eps.tolist(), [1., 9.])
            pending, = (self.root / 'pending').rglob('*.json')
            self.assertEqual(PATH.read_json(pending)['event_days'], [20261030])
            self.assertEqual(Load.df(pending.parent / 'before.feather').eps.tolist(), [1., 9.])
            self.assertEqual(PATH.read_json(pending)['added'], 3)
            self.assertEqual(Load.df(pending.parent / 'after.feather').eps.iloc[-1], 8.)
            # Normal publication retains the old and new rows in the same period.
            self.assertTrue(versions.publish_period('indicator', 20250630, fresh.assign(secid=[300600, 300600, 300601])))
            stored = Load.df(self.path)
            snapshot = observed_rows(stored)
            self.assertEqual(snapshot.ann_date.tolist(), ['20261030', '20261030', '20250825'])
            self.assertEqual(snapshot.eps.isna().sum(), 1)
            self.assertEqual(stored.eps.iloc[:2].tolist(), [1., 9.])
            self.assertEqual(legacy_rows(stored).eps.dropna().tolist(), [1., 2., 8.])
            receipt, = (self.root / 'versions').rglob('*.json')
            self.assertEqual(PATH.read_json(receipt)['added'], 3)
            calls.clear()
            self.assertEqual(versions.refresh_disclosures('indicator', 20261030, request, cursor=self.cursor), 0)
            self.assertTrue(all('ann_date' in kw for kw in calls))
            publish.assert_called_once()
            self.assertFalse(versions._matches('indicator', snapshot, revised.iloc[:1]))
            self.assertFalse(versions._matches('indicator', snapshot.assign(roic=1.), revised))
            with self.assertRaises(ValueError):
                versions._events('indicator', 20261029, lambda **kw: revised)
            with self.assertRaises(ValueError):
                versions._events('indicator', 20261030, lambda **kw: revised.drop(columns='eps'))
            before = self.path.read_bytes()
            with (patch.object(DB, 'save', return_value=False), self.assertRaises(OSError)):
                versions.publish_period('indicator', 20250630, first.assign(secid=300600))
            publish.assert_called_once()
            self.assertEqual(self.path.read_bytes(), before)

    def test_missing_column_across_indicator_days_keeps_the_step_pending(self):
        first = pd.DataFrame([dict(ts_code='300600.SZ', ann_date='20261028', end_date='20250630',
                                   update_flag='1', eps=1., fcfe=None, fcff=3.)])
        later = first.assign(ann_date='20261029', roic=None)
        with (patch.object(versions, '_events', side_effect=[first, later, later.iloc[:0]]),
              patch.object(versions, '_capture_indicator') as capture):
            with self.assertRaisesRegex(ValueError, 'inconsistent disclosure columns'):
                versions.refresh_disclosures('indicator', 20261030, Mock(), cursor=self.cursor)
            capture.assert_not_called()
            self.assertEqual(PATH.read_json(self.cursor), {'start': 20261028})

    def test_repeated_changes_keep_each_observation_and_distinct_snapshot_sizes(self):
        other = self.current.assign(ts_code='000002.SZ')
        later = self.current.assign(revenue=3.)
        with patch.object(history, '_root', return_value=self.root):
            first = history.preserve_change('income', 20200630, self.current, later, source='audit', cutoff=20261201)
            again = history.preserve_change('income', 20200630, pd.concat([self.current, other]),
                                            pd.concat([later, other]), source='audit', cutoff=20261210)
            assert first is not None and again is not None
            self.assertEqual(first.parent, again.parent)
            self.assertNotEqual(first, again)
            self.assertEqual(PATH.read_json(first)['stored'], 1)
            self.assertEqual(PATH.read_json(again)['stored'], 2)
            self.assertEqual(PATH.read_json(again)['observed'], 20261210)

    def test_initial_stat_failure_does_not_stall_rotation(self):
        with (patch.object(history, '_root', return_value=self.root),
              patch.object(DB, 'DBPath', return_value=self.table), patch.object(DB, 'dates', return_value=[]),
              patch.object(history.CALENDAR, 'qe_within', return_value=[20200331, 20200630]),
              patch.object(history, 'snapshot_identity', side_effect=PermissionError)):
            for day in (20261201, 20261202):
                with self.assertRaises(PermissionError):
                    history.audit_period('income', day, Mock())
            state = PATH.read_json(self.root / 'audit' / 'income.json')
            self.assertEqual(set(state['periods']), {'20200331', '20200630'})
            self.assertEqual(state['periods']['20200630']['status'], 'failed')

    def test_indicator_update_requests_disclosures_and_background_comparison(self):
        with (patch.object(FinaIndicator, 'api', Mock()),
              patch('src.data.download.tushare.task.t02_fina.refresh_disclosures', return_value=0) as refresh):
            self.assertEqual(FinaIndicator.update_missing(), Base.UpdateFlag.SKIPPED)
            self.assertEqual(refresh.call_args.args[0], 'indicator')
            self.assertTrue(refresh.call_args.kwargs['audit'])

    def test_rotating_history_check_compares_multiplicity_without_touching_live_inputs(self):
        old = pd.concat([self.current, self.current], ignore_index=True).assign(secid=976)
        Save.df(old, self.path)
        prior = self.path.read_bytes()
        fetch = Mock(return_value=old.iloc[:1].copy())
        with (patch.object(history, '_root', return_value=self.root),
              patch.object(DB, 'DBPath', return_value=self.table), patch.object(DB, 'save') as publish,
              patch.object(DB, 'dates', return_value=[20200630, 20270331, 20201230]),
              patch.object(history.CALENDAR, 'qe_within', return_value=[20200331])):
            for _ in range(2):
                history.audit_period('income', 20261030, fetch)
            fetch.assert_called_once_with(20200630)
            cursor = self.root / 'audit' / 'income.json'
            result = PATH.read_json(cursor)['periods']['20200630']
            self.assertEqual(result['status'], 'different')
            self.assertEqual(PATH.read_json(Path(result['receipt']))['removed'], 1)
            fetch.side_effect = TimeoutError
            with self.assertRaises(TimeoutError):
                history.audit_period('income', 20261031, fetch)
            self.assertEqual(fetch.call_args.args, (20200331,))
            self.assertEqual(PATH.read_json(cursor)['periods']['20200331']['status'], 'failed')
            fetch.side_effect = None
            fetch.return_value = old.iloc[::-1, ::-1].assign(revenue=old.revenue.astype('float64'))
            history.audit_period('income', 20261101, fetch)
            self.assertEqual(PATH.read_json(cursor)['periods']['20200630']['status'], 'matched')
            self.assertEqual(self.path.read_bytes(), prior)
            publish.assert_not_called()

    def test_audit_failure_is_separate_from_disclosure_cursor(self):
        Save.df(pd.concat([self.current, self.original]).assign(secid=976), self.path)
        with (patch.object(DB, 'DBPath', return_value=self.table),
              patch.object(versions, 'audit_period', side_effect=TimeoutError),
              patch.object(versions.Logger, 'warning') as warning):
            self.assertEqual(versions.refresh_disclosures('income', 20230630, self.request,
                                                         cursor=self.cursor, audit=True), 0)
            self.assertEqual(PATH.read_json(self.cursor)['through'], 20230630)
            warning.assert_called_once()

    def test_pit_dates_and_same_day_priority(self):
        self.original = pd.concat([self.original, _filing(kind='5'), _filing('20230701', '5'),
                                   _original().assign(ts_code='002222.SZ')])
        frame = versions.fetch_snapshot('income', 20200630, self.request)
        self.assertEqual(frame.report_type.tolist(), ['1', '5'])
        frame = frame.assign(ann_date=frame.f_ann_date.astype(int), end_date=20200630)

        def asof(day):
            return _select_pit_rows(frame, 'n_income_attr_p', day, 'income').n_income_attr_p.tolist()

        self.assertEqual(asof(20200830), [])
        self.assertEqual(asof(20220329), [171760495.37])
        self.assertEqual(asof(20230629), [171760495.37])
        self.assertEqual(asof(20230630), [178604377.70])

    def test_original_ties_retained_and_invalid_pages_rejected(self):
        self.original = pd.concat([self.original, self.original.assign(n_income_attr_p=3.)])
        frame = versions.fetch_snapshot('income', 20200630, self.request)
        self.assertEqual(frame.report_type.tolist(), ['1', '5', '5'])
        for malformed in (_filing(), _original().assign(f_ann_date=None), _original().assign(f_ann_date='20190831'),
                          _original().drop(columns='total_profit')):
            self.original = malformed
            with self.assertRaises(ValueError):
                versions.fetch_snapshot('income', 20200630, self.request)
        self.original = _original().iloc[:0]
        self.assertEqual(len(versions.fetch_snapshot('income', 20200630, self.request)), 1)

    def test_empty_originals_cannot_erase_verified_version(self):
        Save.df(versions.fetch_snapshot('income', 20200630, self.request), self.path)
        with (patch.object(DB, 'DBPath', return_value=self.table),
              patch.object(DB, 'save', side_effect=lambda df, *a, **kw: Save.df(df, self.path))):
            self.assertTrue(versions.publish_period('income', 20200630, self.current.assign(secid=976)))
        stored = Load.df(self.path)
        self.assertEqual(legacy_rows(stored).report_type.tolist(), ['1', '5'])
        self.assertEqual(observed_rows(stored).report_type.tolist(), ['1'])

    def test_old_period_checked_once_and_first_cursor_survives_race(self):
        Save.df(_original().assign(report_type='1', secid=976), self.path)
        with (patch.object(DB, 'DBPath', return_value=self.table),
              patch.object(versions, 'publish_period', return_value=False) as publish):
            with self.assertRaises(RuntimeError):
                self.refresh()
            self.assertEqual(PATH.read_json(self.cursor), {'start': 20230628})
            self.assertIsNotNone(publish.call_args.kwargs['expected'])
            publish.return_value = True
            self.assertEqual(self.refresh(20230705), 1)
            self.assertEqual(PATH.read_json(self.cursor)['through'], 20230705)
            Save.df(publish.call_args.args[2], self.path)
            self.calls.clear()
            self.assertEqual(self.refresh(20230709), 0)
            days = {kw['f_ann_date'] for kw in self.calls}
            self.assertEqual(len(days), 6)
            self.assertIn('20230708', days)
            self.assertEqual(publish.call_count, 2)

    def test_late_original_after_matching_correction(self):
        Save.df(self.current.assign(secid=976), self.path)
        with (patch.object(DB, 'DBPath', return_value=self.table),
              patch.object(versions, 'publish_period', return_value=True) as publish):
            self.assertEqual(self.refresh(), 1)
            Save.df(publish.call_args.args[2], self.path)
            self.assertEqual(self.refresh(20230701), 0)
            publish.assert_called_once()

    def test_earlier_default_is_not_a_receipt_for_the_original(self):
        self.current = pd.concat([_filing('20210115', value=175000000.), self.current], ignore_index=True)
        original = self.original
        self.original = original.iloc[:0]
        Save.df(self.current.assign(secid=976), self.path)
        with (patch.object(DB, 'DBPath', return_value=self.table),
              patch.object(versions, 'publish_period', return_value=True) as publish):
            self.assertEqual(self.refresh(), 0)
            publish.assert_not_called()
            self.original = original
            self.assertEqual(self.refresh(20230701), 1)
            Save.df(publish.call_args.args[2], self.path)
            self.assertEqual(self.refresh(20230702), 0)
            publish.assert_called_once()

    def test_matching_event_records_a_lost_verified_original(self):
        old = pd.concat([self.current, self.original.assign(ts_code='000002.SZ')]).assign(secid=[976, 2])
        Save.df(old, self.path)
        snapshot = self.current.assign(secid=976)
        with (patch.object(DB, 'DBPath', return_value=self.table),
              patch.object(versions, 'fetch_snapshot', return_value=snapshot),
              patch.object(DB, 'save', side_effect=lambda df, *a, **kw: Save.df(df, self.path))):
            self.assertEqual(self.refresh(), 1)
            self.assertEqual(PATH.read_json(self.cursor)['through'], 20230630)
        self.assertEqual(legacy_rows(Load.df(self.path)).secid.tolist(), [976, 2])

    def test_disclosure_filter_and_complete_period_must_agree(self):
        with self.assertRaises(ValueError):
            versions._events('income', 20230629, lambda offset, limit, **kw: self.current.iloc[offset:offset + limit])
        with (patch.object(DB, 'DBPath', return_value=self.table),
              patch.object(versions, 'fetch_snapshot', return_value=_filing(value=2.)),
              patch.object(versions, 'publish_period') as publish):
            with self.assertRaises(ValueError):
                self.refresh()
            publish.assert_not_called()
            self.assertNotIn('through', PATH.read_json(self.cursor))

    def test_skipped_window_still_reconciles(self):
        with (patch.object(IncomeStatement, 'api', Mock()),
              patch('src.data.download.tushare.task.t02_fina.refresh_disclosures', return_value=2) as refresh):
            self.assertEqual(IncomeStatement.update_missing(), Base.UpdateFlag.SUCCESS)
            self.assertEqual(refresh.call_args.args[0], 'income')

    def test_plan_skips_malformed_and_includes_missing_quarters(self):
        with (patch.object(DB, 'dates', return_value=[19970331, 20200630, 34391125, 20280331]),
              patch.object(job.CALENDAR, 'update_to', return_value=20261224)):
            plan = job._version_targets()
        self.assertIn(('income', 19970331), plan)
        self.assertIn(('cashflow', 20200331), plan)
        self.assertNotIn(('cashflow', 34391125), plan)
        self.assertNotIn(('balance', 20280331), plan)
        self.assertEqual(len(plan), len(set(plan)))

    def test_history_reuses_only_completed_version_receipts(self):
        rows = versions.fetch_snapshot('income', 20200630, self.request)
        with (closing(sqlite3.connect(':memory:')) as db,
              patch.object(job, '_version_targets', return_value=[('income', 20200630), ('balance', 20200630)]) as plan,
              patch.object(DB, 'DBPath', return_value=self.table), patch.object(job, 'show_progress'),
              patch.object(job, 'TS', Mock()), patch.object(job, 'fetch_period', return_value=rows),
              patch.object(job, 'publish_period', side_effect=[True, False, True]) as publish):
            for result in ['waiting on data', 'complete', 'complete']:
                self.assertEqual(job._execute(db, Mock(), 0, ('versions',), 'financial_versions_v1')[0], result)
            plan.assert_called_once()
            self.assertEqual([call.args[0] for call in publish.call_args_list], ['income', 'balance', 'balance'])
            self.assertIn('"original_rows": 1', db.execute(
                "SELECT value FROM checkpoints WHERE item='income/20200630'").fetchone()[0])

    def test_period_window_cannot_overwrite_concurrent_history(self):
        frame = versions.fetch_snapshot('income', 20200630, self.request)
        with (patch.object(DB, 'DBPath', return_value=self.table),
              patch.object(IncomeStatement, 'check_server_down', return_value=False),
              patch.object(IncomeStatement, 'get_data', return_value=frame),
              patch('src.data.download.tushare.task.t02_fina.publish_period', return_value=False) as publish):
            with self.assertRaisesRegex(RuntimeError, 'concurrent publication'):
                IncomeStatement().update_dates([20200630])
            self.assertTrue(publish.call_args.kwargs['expect_absent'])
