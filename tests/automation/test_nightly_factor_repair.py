"""Verify publication integrity and resume boundaries for historical repairs."""
from __future__ import annotations

from contextlib import closing, redirect_stderr
from io import StringIO
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from src.ops import nightly_factor_repair as nightly
from src.proj import Dates


class NightlyFormulaRepairTest(unittest.TestCase):
    def test_parallel_replacement_and_stale_handoff_cannot_seal(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        db = self.enterContext(closing(sqlite3.connect(':memory:')))
        guard = nightly.Checkpoint()
        guard.lease_generation = 1
        repair = nightly.Repair(db, guard, 0)
        factor = Mock(factor_name='btop', category1='value')
        days = [20250102, 20250103, 20250106]
        paths = {day: root / f'{day}.feather' for day in days}
        for path in paths.values():
            path.write_bytes(b'initial')
        factor.target_path.side_effect = paths.get
        repair.mark('factor', 'btop/20250106', nightly._fingerprint(paths[days[-1]]))

        def run(lease, profile, waiting, workers, publish, *, ready):
            self.assertEqual(set(waiting), set(days[:2]))
            for day in waiting:
                self.assertTrue(ready(day, 'btop'))
                if replace:
                    paths[day].write_bytes(b'new generation')
                publish(nightly.Value(day, 'btop', pd.DataFrame({'secid': [1], 'btop': [2.]})))
            lease.lease_generation += 1
            paths[days[-1]].write_bytes(b'replaced during handoff')

        with (patch.object(nightly, 'checkpoint_item'), patch.object(nightly, 'worker_limit', return_value=2),
              patch.object(nightly, 'parallel_values', side_effect=run), patch.object(repair, 'publish') as publish):
            replace = True
            with self.assertRaisesRegex(nightly.MaintenanceYield, 'target changed'):
                nightly._values(repair, [factor], {'btop': days})
            publish.assert_not_called()
            self.assertIsNone(repair.read('factor', 'btop/20250102'))
            replace = False
            with self.assertRaisesRegex(nightly.MaintenanceYield, 'receipt changed'):
                nightly._values(repair, [factor], {'btop': days})
            self.assertEqual(publish.call_count, 2)
            self.assertEqual(repair.read('factor', 'btop/20250102'), nightly._fingerprint(paths[days[0]]))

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
                factor.stats_stored_dates.side_effect = ValueError('incompatible return_version')
                with self.assertRaisesRegex(ValueError, 'return_version'):
                    nightly._stats(repair, [factor], manifest)
            factor.update_periodic_stats.assert_called_once()
            self.assertEqual(factor.update_periodic_stats.call_args.args, ('daily', [20250422]))

    def test_old_completed_repair_replays_published_inputs_before_stats_and_blocks(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        day = 20250422
        ledger = root / 'host' / 'stock_factor_formulas_v1'
        ledger.mkdir(parents=True)
        with closing(sqlite3.connect(ledger / 'progress.sqlite')) as db:
            nightly._Repair(db, Mock(), 0).mark('run', 'complete')

        names = ('btop', 'btop_augment', 'valuation_augment')
        files = {name: root / f'{name}.feather' for name in names}
        for name, path in files.items():
            pd.DataFrame({'secid': [1], name: [.2]}).to_feather(path)
        factors = {}
        for name in names:
            factor = Mock(factor_name=name, db_key=name, category1='value')
            factor.target_path.return_value = files[name]
            factor.stored_dates.return_value = [day]
            factor.validate_value.side_effect = lambda frame, *args, **kwargs: frame
            factor.stats_stored_dates.return_value = {'daily': Dates([day])}
            factors[name] = factor

        raw = pd.DataFrame({'secid': [1, 1], 'end_date': [20241231, 20241231], 'update_flag': [1, 0],
                            'f_ann_date': [20250301, 20250401], 'total_hldr_eqy_exc_min_int': [20., 40.]})
        btop = nightly.FactorCalculator.get('btop')
        output = StringIO()

        def calculate_base(date):
            text = output.getvalue()
            self.assertRegex(text, r'\d{2}:\d{2}:\d{2}\|INFO[^\n]*base formulas \| 20250422–20250422')
            self.assertIn('dependent formulas level 2', text)
            self.assertIn('fit/value, predict/value', text)
            return btop(date)

        factors['btop'].side_effect = calculate_base
        factors['btop_augment'].side_effect = lambda date: pd.read_feather(files['btop']).rename(
            columns={'btop': 'btop_augment'})
        factors['valuation_augment'].side_effect = lambda date: pd.read_feather(files['btop_augment']).rename(
            columns={'btop_augment': 'valuation_augment'})

        groups = [tuple(name for name in group if name in factors) for group in nightly._factor_groups()]
        self.enterContext(patch.object(nightly, '_factor_groups', return_value=groups))
        self.enterContext(patch.object(nightly.FactorCalculator, 'get', side_effect=factors.__getitem__))
        self.enterContext(patch.object(nightly, 'PATH', SimpleNamespace(local=root)))
        self.enterContext(patch.object(nightly, 'MACHINE', SimpleNamespace(name='host')))
        self.enterContext(patch.object(nightly.DATAVENDOR, 'secid', return_value=[1]))
        self.enterContext(patch.object(nightly.DATAVENDOR.BS, 'gets', return_value=raw.set_index('end_date')))
        self.enterContext(patch.object(nightly.DATAVENDOR.TRADE, 'get_val',
                                       return_value=pd.DataFrame({'secid': [1], 'total_mv': [100.]})))
        self.enterContext(patch.object(nightly, 'DBPath', side_effect=lambda src, name: Mock(
            path_exact=Mock(return_value=files[name]))))
        self.enterContext(patch.object(nightly.DB, 'path', return_value=root / 'stats'))
        self.enterContext(patch.object(nightly.DataBlock, 'preprocess_lock'))
        self.enterContext(patch.object(nightly.DataBlock, 'path_preprocess', return_value=root))
        observations = []

        def observe(*args, **kwargs):
            observations.append(pd.read_feather(files['valuation_augment'])['valuation_augment'].item())
            return True

        for factor in factors.values():
            factor.update_periodic_stats.side_effect = observe
        self.enterContext(patch.object(nightly, 'rebuild_block', side_effect=observe))
        with redirect_stderr(output):
            self.assertEqual(nightly.factor_formula_repair(Mock(), 0, 0)[0], 'complete')
        with redirect_stderr(StringIO()) as skipped:
            status, message = nightly.factor_formula_repair(Mock(), 0, 0)
            self.assertEqual(status, 'complete')
            self.assertIn('previously published, skipping', message)
        self.assertEqual(skipped.getvalue(), '')
        self.assertEqual(observations, [.4] * 5)
        for name, factor in factors.items():
            factor.assert_called_once_with(day)
            self.assertEqual(pd.read_feather(files[name])[name].item(), .4)

    def test_manifest_contains_dividend_and_valuation_dependency_chain(self):
        roots, intermediate, last = nightly._factor_groups()
        for name in ('btop', 'etop', 'cfev', 'btop_rank3y', 'etop_rank1y', 'dtop_rank3y', 'dtop_stability',
                     'inday_amap_orig', 'outperform_sales', 'epg_est', 'pead_aog', 'liab_ta', 'sales_gro5y'):
            self.assertIn(name, roots)
        self.assertIn('btop_augment', intermediate)
        self.assertEqual(last, ('valuation_augment',))
        self.assertNotIn('dtop_rank1y', roots)
        self.assertIn('calc_valuation', nightly.valuation_static.__all__)
        self.assertNotIn('calc_valuation', roots)
        self.assertNotIn('DenominatorType', roots)
