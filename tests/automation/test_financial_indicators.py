"""Validate scoping and durable progress for the Beijing indicator replay."""
from __future__ import annotations

from contextlib import closing, nullcontext
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from src.ops.maintenance_jobs import financial_indicators as job
from src.ops.maintenance_work import _continuous

__all__ = []


class FinancialIndicatorsTest(unittest.TestCase):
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
