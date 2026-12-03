"""Verify publication integrity and resume boundaries for historical repairs."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from src.automation import nightly_factor_repair as nightly
from src.proj import Dates


class NightlyFormulaRepairTest(unittest.TestCase):
    def test_guard_before_publication_preserves_original_then_resumes(self):
        with TemporaryDirectory() as work, closing(sqlite3.connect(':memory:')) as db:
            path = Path(work) / 'factor.feather'
            prior = pd.DataFrame({'secid': [1], 'factor': [.25]})
            new = pd.DataFrame({'secid': [1], 'factor': [.75]})
            prior.to_feather(path)
            guard = Mock(side_effect=RuntimeError('cutoff'))
            repair = nightly._Repair(db, guard, 0)
            with patch.object(nightly, 'DBPath', return_value=Mock(path_exact=Mock(return_value=path))):
                with self.assertRaisesRegex(RuntimeError, 'cutoff'):
                    repair.publish(new, 'factor', 'factor', 20250422)
                pd.testing.assert_frame_equal(pd.read_feather(path), prior)
                self.assertEqual(list(Path(work).iterdir()), [path])
                guard.side_effect = None
                repair.publish(new, 'factor', 'factor', 20250422)
                repair.publish(new, 'factor', 'factor', 20250422)
            pd.testing.assert_frame_equal(pd.read_feather(path), new)
            original = path.parent / f'.{nightly._REVISION}_backup' / path.name
            pd.testing.assert_frame_equal(pd.read_feather(original), prior)

    def test_replaced_input_invalidates_dependent_factor_stats_and_block(self):
        with closing(sqlite3.connect(':memory:')) as db:
            repair = nightly._Repair(db, Mock(), 0)
            factor = Mock(factor_name='btop_rank3y', category1='value')
            repair.mark('factor', 'btop_augment/20250422')
            repair.mark('factor', 'btop_augment/20250423')
            repair.mark('factor', 'valuation_augment/20250422')
            repair.mark('stats', 'valuation_augment/daily/20250422-20250423')
            stage = f'{nightly._REVISION}_block'
            repair.mark(stage, 'fit/value/202504-20250430')
            repair.mark(stage, 'fit/value')
            repair.mark(stage, 'fit/hf_momentum')
            repair.invalidate_derived(factor, 20250422)
            self.assertIsNone(repair.read('factor', 'btop_augment/20250422'))
            self.assertTrue(repair.read('factor', 'btop_augment/20250423'))
            self.assertIsNone(repair.read('factor', 'valuation_augment/20250422'))
            self.assertIsNone(repair.read('stats', 'valuation_augment/daily/20250422-20250423'))
            self.assertIsNone(repair.read(stage, 'fit/value/202504-20250430'))
            self.assertIsNone(repair.read(stage, 'fit/value'))
            self.assertTrue(repair.read(stage, 'fit/hf_momentum'))

    def test_stats_only_for_existing_revised_days(self):
        with TemporaryDirectory() as work, closing(sqlite3.connect(':memory:')) as db:
            path = Path(work) / 'stats'
            path.touch()
            repair = nightly._Repair(db, Mock(), 0)
            factor = Mock(factor_name='btop_rank3y', db_key='sample')
            factor.stats_stored_dates.return_value = {'daily': Dates([20250422, 20250423])}
            with patch.object(nightly.DB, 'path', return_value=path):
                manifest = {'btop_rank3y': [20250422, 20250424]}
                nightly._stats(repair, [factor], manifest)
                nightly._stats(repair, [factor], manifest)
            factor.update_periodic_stats.assert_called_once()
            self.assertEqual(factor.update_periodic_stats.call_args.args, ('daily', [20250422]))

    def test_manifest_contains_dividend_and_valuation_dependency_chain(self):
        roots, intermediate, last = nightly._factor_groups()
        for name in ('btop_rank3y', 'etop_rank1y', 'dtop_rank3y', 'dtop_stability', 'inday_amap_orig'):
            self.assertIn(name, roots)
        self.assertIn('btop_augment', intermediate)
        self.assertEqual(last, ('valuation_augment',))
        self.assertNotIn('dtop_rank1y', roots)
