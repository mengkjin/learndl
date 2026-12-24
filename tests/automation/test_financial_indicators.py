"""Validate scoping and durable progress for the Beijing indicator replay."""
from __future__ import annotations

from contextlib import closing, nullcontext
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from src.ops import nightly_factor_repair
from src.ops.maintenance_jobs import financial_indicators as job
from src.ops.maintenance_work import _continuous

__all__ = []


class FinancialIndicatorsTest(unittest.TestCase):
    def test_reviewed_prior_listing_is_a_single_row_repair_only(self):
        day, name = 20241231, 'liab_equ'
        path = Path(self.enterContext(TemporaryDirectory())) / 'fixture.feather'
        path.touch()
        old = pd.DataFrame({'secid': [920469, 3], name: [0.4, float('nan')]})
        current = pd.DataFrame({'secid': [3, 1391, 920469], name: [float('nan'), 0.1398, 0.4]})
        desc = pd.DataFrame([dict(secid=1391, list_dt=20241230, delist_dt=99991231, exchange_name='SZSE')])
        factor = Mock(factor_name=name, return_value=current)
        factor.target_path.return_value = path
        factor.load_factor.return_value = old
        factor.validate_value.side_effect = lambda frame, *a, **kw: frame
        with (patch.object(job.DB, 'load', return_value=desc) as listings,
              patch.object(job.DATAVENDOR, 'secid', return_value=current.secid) as pool):
            ledger = Mock()
            job._repair(ledger, factor, day, [920469], reconcile_listings=True)
            ledger.mark.assert_any_call('writes', 'liab_equ/20241231', {
                'missing': 0, 'filled': 0, 'revised': 0, 'listed': {'1391': 20241230}})
            expected = pd.concat([old, current.iloc[[1]]], ignore_index=True)
            pd.testing.assert_frame_equal(ledger.publish.call_args.args[0], expected)
            for history, result, date, enabled in [
                (desc, current, day, False),
                (desc, current, 20250102, True),
                (desc.assign(list_dt=20241227), current, day, True),
                (desc.assign(exchange_name='SSE'), current, day, True),
                (desc.assign(delist_dt=day), current, day, True),
                (pd.concat([desc, desc]), current, day, True),
                (desc, current.replace(0.1398, float('nan')), day, True),
                (desc, current.replace(0.1398, float('inf')), day, True),
                (desc, current.replace(0.4, 0.5), day, True),
                (desc, current.iloc[1:], day, True),
                (desc, pd.concat([current, current.iloc[[1]].assign(secid=9)]), day, True),
            ]:
                listings.return_value = history
                factor.return_value = result
                pool.return_value = result.secid
                ledger = Mock()
                with self.assertRaises(job.ReplayUniverseError):
                    job._repair(ledger, factor, date, None, reconcile_listings=enabled)
                ledger.mark.assert_not_called()
                ledger.publish.assert_not_called()

    def test_delisted_only_change_is_backed_up_and_resumes_after_replace(self):
        from src.proj import Load, Save

        root = Path(self.enterContext(TemporaryDirectory()))
        path = root / 'anndt_phigh.20250213.feather'
        day, name = 20250213, 'anndt_phigh'
        old = pd.DataFrame({'secid': [5, 600898, 3], name: [0.4, -0.051, 0.2]})
        Save.df(old, path, overwrite=True)
        current = old.iloc[[2, 0]].reset_index(drop=True)
        factor = Mock(factor_name=name, return_value=current)
        factor.target_path.return_value = path
        factor.load_factor.side_effect = lambda _: Load.df(path)
        factor.validate_value.side_effect = lambda frame, *args, **kwargs: frame
        listing = pd.DataFrame(dict(secid=[600898], list_dt=[19960418], delist_dt=[20250210], exchange_name=['SSE']))
        db = self.enterContext(closing(sqlite3.connect(':memory:')))
        ledger = job.Repair(db, Mock(), 0, revision='test', scoped=True)
        item = f'{name}/{day}'
        with (patch.object(job.DB, 'load', return_value=listing) as desc,
              patch.object(job.DATAVENDOR, 'secid', return_value=[3, 5]),
              patch.object(nightly_factor_repair, 'DBPath') as descriptor):
            descriptor.return_value.path_exact.return_value = path
            descriptor.return_value.clear_date_cache.side_effect = InterruptedError()
            with self.assertRaises(InterruptedError):
                job._repair(ledger, factor, day, None)
            self.assertIsNone(ledger.read('values', item))
            self.assertEqual(ledger.read('writes', item),
                             dict(missing=0, revised=0, filled=0, delisted={'600898': 20250210}))
            pd.testing.assert_frame_equal(Load.df(root / '.test_backup' / path.name), old)
            pd.testing.assert_frame_equal(Load.df(path), old.iloc[[0, 2]].reset_index(drop=True))
            job._repair(ledger, factor, day, None)
            self.assertIs(ledger.read('values', item), True)
            descriptor.assert_called_once()
            desc.assert_called_once()

    def test_symmetric_listing_changes_preserve_first_day_nan_and_actual_values(self):
        day, name = 20251205, 'liab_equ'
        path = Path(self.enterContext(TemporaryDirectory())) / 'panel.feather'
        path.touch()
        factor = Mock(factor_name=name)
        factor.target_path.return_value = path
        factor.validate_value.side_effect = lambda frame, *a, **kw: frame
        listings = pd.DataFrame(dict(secid=[603388, 688795], list_dt=[20170324, day],
                                     delist_dt=[day, 99991231], exchange_name='SSE'))
        with (patch.object(job.DB, 'load', return_value=listings) as desc,
              patch.object(job.DATAVENDOR, 'secid', return_value=[1, 688795])):
            for ids, value in [([603388, 1], float('nan')), ([603388, 1], 0.7122), ([1], 0.7122)]:
                with self.subTest(ids=ids, value=value):
                    ledger = Mock()
                    factor.load_factor.return_value = pd.DataFrame({'secid': ids, name: 0.2})
                    factor.return_value = pd.DataFrame({'secid': [1, 688795], name: [0.2, value]})
                    job._repair(ledger, factor, day, None)
                    pd.testing.assert_frame_equal(ledger.publish.call_args.args[0], factor.return_value)
                    receipt = ledger.mark.call_args_list[0].args[2]
                    self.assertEqual(receipt['listed'], {'688795': day})
                    self.assertEqual(receipt.get('delisted'), {'603388': day} if len(ids) == 2 else None)
            for targets in ([1], [688795], [603388]):
                ledger = Mock()
                factor.load_factor.return_value = pd.DataFrame({'secid': [603388, 1], name: [0.3, -1.]})
                job._repair(ledger, factor, day, targets, reconcile_listings=True)
                pd.testing.assert_frame_equal(ledger.publish.call_args.args[0], factor.return_value)
            for invalid in [listings.assign(list_dt=20251204), listings.assign(exchange_name='UNKNOWN'),
                            listings.assign(delist_dt=day), pd.concat([listings, listings])]:
                desc.return_value = invalid
                ledger = Mock()
                with self.assertRaises(job.ReplayUniverseError):
                    job._repair(ledger, factor, day, None)
                ledger.mark.assert_not_called()
                ledger.publish.assert_not_called()

    def test_only_confirmed_exits_in_an_otherwise_complete_universe_can_be_removed(self):
        day, name = 20250210, 'anndt_phigh'
        path = Path(self.enterContext(TemporaryDirectory())) / 'fixture.feather'
        path.touch()
        old = pd.DataFrame({'secid': [600898, 2, 3], name: [0.5, 0.2, 0.3]})
        factor = Mock(factor_name=name)
        factor.target_path.return_value = path
        factor.load_factor.return_value = old
        factor.validate_value.side_effect = lambda frame, *a, **kw: frame
        valid = dict(secid=600898, list_dt=19960418, delist_dt=day, exchange_name='SSE')
        for label, listings, ids, pool in [
            ('still listed', [dict(valid, delist_dt=99991231)], [2, 3], [2, 3, 600898]),
            ('future delisting', [dict(valid, delist_dt=20250211)], [2, 3], [2, 3]),
            ('unknown', [dict(valid, secid=99)], [2, 3], [2, 3]),
            ('duplicate history', [valid, valid], [2, 3], [2, 3]),
            ('invalid delisting', [dict(valid, delist_dt=20250200)], [2, 3], [2, 3]),
            ('short date', [dict(valid, delist_dt=2025011)], [2, 3], [2, 3]),
            ('missing listing', [dict(valid, list_dt=-1)], [2, 3], [2, 3]),
            ('invalid interval', [dict(valid, list_dt=day)], [2, 3], [2, 3]),
            ('mixed gap', [valid], [2], [2, 3]),
            ('missing live member', [valid], [2, 3], [2, 3, 4]),
            ('unexpected replacement', [valid], [2, 3, 4], [2, 3, 4]),
            ('duplicate result', [valid], [2, 3, 3], [2, 3]),
        ]:
            factor.return_value = pd.DataFrame({'secid': ids, name: 0.1})
            ledger = Mock()
            with (self.subTest(label=label),
                  patch.object(job.DB, 'load', return_value=pd.DataFrame(listings)),
                  patch.object(job.DATAVENDOR, 'secid', return_value=pool)):
                with self.assertRaisesRegex(ValueError, 'universe|listed securities|duplicate securities'):
                    job._repair(ledger, factor, day, None)
                ledger.mark.assert_not_called()
                ledger.publish.assert_not_called()
        factor.return_value = pd.DataFrame({'secid': [3, 2], name: [0.31, 0.2]})
        ledger = Mock()
        with (patch.object(job.DB, 'load', return_value=pd.DataFrame([valid])),
              patch.object(job.DATAVENDOR, 'secid', return_value=[2, 3])):
            job._repair(ledger, factor, day, None)
            self.assertEqual(ledger.publish.call_args.args[0][name].tolist(), [0.2, 0.31])
            self.assertEqual(ledger.mark.call_args_list[0].args[2]['revised'], 1)
            with self.assertRaisesRegex(ValueError, 'missing securities'):
                job._repair(ledger, factor, day, [600898])
            ledger.publish.assert_called_once()

    def test_beijing_alias_replay_guards_against_collisions_and_real_gaps(self):
        from src.proj import DB, Load, Save

        name = 'anndt_phigh'
        day = 20220706
        ledger = Mock()
        ledger.read.return_value = None
        path = Path(self.enterContext(TemporaryDirectory())) / 'factor.feather'
        factor = Mock(factor_name=name)
        factor.target_path.return_value = path
        factor.load_factor.side_effect = lambda day: Load.df(path)
        factor.validate_value.side_effect = lambda frame, *args, **kwargs: frame
        factor.return_value = pd.DataFrame({'secid': [920821, 1], name: [0.5, 1.]})
        empty = pd.DataFrame(columns=['secid', 'list_dt', 'delist_dt', 'exchange_name'])
        self.enterContext(patch.object(job.DB, 'load', return_value=empty))
        for code, error in [(837821, None), (555555, '555555'), (1, 'duplicate securities')]:
            ledger.reset_mock()
            Save.df(pd.DataFrame({'secid': [code, 1], name: [0.5, 1.]}), path, overwrite=True)
            if error:
                with self.assertRaisesRegex(ValueError, error):
                    job._repair(ledger, factor, day, None)
                ledger.mark.assert_not_called()
            else:
                self.assertEqual(DB.secid2secid(code), 920821)
                job._repair(ledger, factor, day, None)
                ledger.mark.assert_called_once_with('values', f'{name}/{day}', False)
            ledger.publish.assert_not_called()

    def test_factor_inventory_and_stage_contract(self):
        from src.ops.maintenance_jobs import financial_replay
        tasks = {item.identity for item in _continuous()}
        self.assertFalse(tasks & {'financial_indicators_2025', 'financial_pit_920985'})
        inventory = set().union(*financial_replay._groups(False).values())
        free_cash = set(financial_replay._groups(True)['values'])
        self.assertEqual(free_cash, set(job._INPUTS['fcfe']))
        self.assertTrue(free_cash.isdisjoint(inventory))
        self.assertTrue({'liab_equ', 'liab_ta', 'ta_equ'} <= inventory)
        indicators = set().union(*(names for field, names in job._INPUTS.items() if field != 'fcfe'))
        self.assertLessEqual(indicators, inventory)

    def test_frozen_scope_uses_only_disputes_at_the_highest_flag(self):
        raw = pd.DataFrame(dict(secid=[920985, 920985, 920030, 920030, 1, 1], ann_date=20250425,
                                update_flag=['1', 1, '0', '1', '1', '1'], cash_ratio=[1., 2.] * 3))
        factor = Mock(category1='quality')
        factor.stored_dates.return_value = [20250428]
        with (patch.object(job.INDI, 'get', return_value=raw.assign(invest_capital=100.)),
              patch.object(job.CF, 'get', return_value=raw),
              patch.object(job.BS, 'get', return_value=raw),
              patch.object(job.IS, 'get', return_value=raw),
              patch.object(job.FactorCalculator, 'get', return_value=factor),
              patch.object(job.DataBlock, 'preprocess_lock', side_effect=lambda *_: nullcontext()),
              patch.object(job.DataBlock, 'preprocess_dates', return_value=[20250428])):
            plan = job._freeze(Mock())
        assert plan is not None
        self.assertEqual(plan['affected']['cash_ratio'], {'920985': 20250425})
        self.assertEqual(plan['values'], {'ratio_cash': [20250428]})
        factor.stored_dates.assert_called_once_with(start=20250425, end=20261211)

    def test_unavailable_annual_partition_does_not_freeze_an_incomplete_scope(self):
        with (closing(sqlite3.connect(':memory:')) as db,
              patch.object(job.INDI, 'get', return_value=pd.DataFrame())):
            self.assertEqual(job._execute(db, Mock(), 0)[0], 'waiting on data')
            self.assertIsNone(db.execute('SELECT 1 FROM checkpoints').fetchone())

    def test_missing_cash_flow_partition_waits_before_freezing(self):
        raw = pd.DataFrame({'secid': [920985], 'invest_capital': [100.]})
        with (closing(sqlite3.connect(':memory:')) as db,
              patch.object(job.INDI, 'get', return_value=raw),
              patch.object(job.BS, 'get', return_value=raw),
              patch.object(job.CF, 'get', return_value=pd.DataFrame())):
            self.assertEqual(job._execute(db, Mock(), 0)[0], 'waiting on data')
            self.assertIsNone(db.execute('SELECT 1 FROM checkpoints').fetchone())

    def test_contracted_range_reuses_changed_value_and_only_refreshes_retained_dates(self):
        db = self.enterContext(closing(sqlite3.connect(':memory:')))
        old = job.Repair(db, Mock(), 0, revision='wider', scoped=True)
        for day in (20250428, 20250429):
            old.mark('values', f'ratio_cash/{day}', True)
        scope = {'values': {'ratio_cash': [20250429]}, 'blocks': {'blocks/fit/quality': [20250429]}}
        factor = Mock(category1='quality')
        with (patch.object(job, '_freeze', return_value=scope),
              patch.object(job, 'receipt_revisions', return_value=['wider']),
              patch.object(job.FactorCalculator, 'get', return_value=factor),
              patch.object(job, '_stats') as stats, patch.object(job, 'show_progress') as report,
              patch.object(job, 'rebuild_block', return_value=True) as blocks):
            self.assertEqual(job._execute(db, Mock(), 0), ('complete', '1/1 indicator factor dates corrected'))
            factor.assert_not_called()
            self.assertEqual(report.call_args.args[2:4], (1, 1))
            self.assertEqual(stats.call_args.args[2], scope['values'])
            self.assertEqual([c.kwargs['repair_dates'] for c in blocks.call_args_list if c.kwargs['repair_dates']],
                             [{20250429}])

    def test_restart_after_replace_preserves_changed_dates_without_rewriting_peers(self):
        db = self.enterContext(closing(sqlite3.connect(':memory:')))
        root = Path(self.enterContext(TemporaryDirectory()))
        name = 'ratio_cash'
        days = [20250428, 20250429]
        scope = {'values': {name: days}, 'affected': {'cash_ratio': {'920985': days[0]}},
                 'blocks': {'blocks/fit/quality': days, 'blocks/predict/quality': [days[1]]}}
        stored = {day: pd.DataFrame({'secid': [920985, 1], name: pd.Series([pd.NA, 3.], dtype='Float64')})
                  for day in days}
        stored[days[1]].loc[0, name] = 2.
        factor = Mock(factor_name=name, db_src='stock_factor', db_key=name, category1='quality')
        factor.return_value = pd.DataFrame({'secid': [1, 920985], name: [300., 2.]})
        factor.target_path.return_value = root / 'factor.feather'
        factor.target_path.return_value.touch()
        factor.load_factor.side_effect = lambda day: stored[day].copy()
        factor.validate_value.side_effect = lambda frame, *args, **kwargs: frame

        def publish(frame, src, key, day, guard):
            self.assertFalse(guard)
            stored[day] = frame
            raise InterruptedError('after replace')

        def rebuild(ledger, revision, frame, key, repair_dates):
            if repair_dates:
                self.assertEqual((frame, key, repair_dates), ('fit', 'quality', {days[0]}))
                return rebuild_retry()
            return True

        guard = Mock()
        rebuild_retry = Mock(side_effect=[False, True])
        with (patch.object(job, '_freeze', return_value=scope) as freeze,
              patch.object(job.FactorCalculator, 'get', return_value=factor),
              patch.object(job.Repair, 'publish', side_effect=publish) as write,
              patch.object(job, '_stats') as stats,
              patch.object(job, 'rebuild_block', side_effect=rebuild)):
            with self.assertRaises(InterruptedError):
                job._execute(db, guard, 0)
            self.assertEqual(job._execute(db, guard, 0)[0], 'waiting on data')
            self.assertEqual(job._execute(db, guard, 0)[0], 'complete')
            self.assertEqual(job._execute(db, guard, 0)[0], 'complete')
            freeze.assert_called_once()
            write.assert_called_once()
            stats.assert_called_once()
            self.assertEqual(stats.call_args.args[2], {name: [days[0]]})
            self.assertEqual(rebuild_retry.call_count, 2)
            self.assertEqual(factor.call_count, 3)
            self.assertEqual(stored[days[0]][name].tolist(), [2., 3.])
