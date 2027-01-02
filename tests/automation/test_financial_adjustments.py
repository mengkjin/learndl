"""Exercise the manual adjustment replay against disposable originals, overlays and ledgers."""
from __future__ import annotations

from contextlib import closing, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.data.transform.multi_kline import nday_kline
from src.data.util.prices.supplement import AdjfactorBook
from src.ops import financial_replay_acceptance as audit, financial_version_replay as launcher
from src.ops.maintenance_jobs import financial_adjustments as adj, financial_replay as job
from src.ops.nightly_factor_repair import Repair
from src.proj import CALENDAR, DB, PATH

__all__ = ['AdjustmentFixture', 'AdjustmentTest']


class AdjustmentFixture(TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.days = list(map(int, CALENDAR.range(20250217, 20250630, 'td', until_today=False)))
        self.original = self.base / 'original'
        self.root = self.base / launcher._ADJUSTED_GENERATION
        data = self.root / 'data-upper'
        self.enterContext(patch.object(PATH, 'data', data))
        self.enterContext(patch.object(PATH, 'db', data / 'DataBase'))
        self.enterContext(patch.object(PATH, 'export', data / 'Export'))
        self.enterContext(patch.object(PATH, 'lc_machine', self.base / 'machine'))
        self.db = self.enterContext(closing(sqlite3.connect(':memory:')))
        self.guard = Mock(spec=launcher._IsolatedCheckpoint)
        self.guard.root = self.root
        self.guard.admission = self.db
        self.guard.record_publication.side_effect = lambda *a: launcher._IsolatedCheckpoint.record_publication(self.guard, *a)
        self.db.execute('CREATE TABLE publications (path TEXT PRIMARY KEY, receipt TEXT, pending TEXT)')
        self.policy = dict(through=20261231, review_asof=20270103, adjfactor_mode='reviewed',
                           supplement_sha256=AdjfactorBook().digest, numeric_review='before_acceptance')
        self.enterContext(patch.object(adj, 'DATAVENDOR'))
        self.addCleanup(launcher._policy.cache_clear)

    def ledger(self, phase):
        return Repair(self.db, self.guard, 0, revision=phase, scoped=True)


class AdjustmentTest(AdjustmentFixture):
    def test_adjusted_inventory_rejects_two_owners(self):
        def duplicate(groups):
            groups['residuals'].append(groups['components'][0])

        with patch.object(adj.financial_bse_dependents, 'expand_groups', side_effect=duplicate):
            with self.assertRaisesRegex(ValueError, 'Duplicate adjusted factor'):
                job._inventory_groups(reviewed=True, adjusted=True)

    def test_no_managed_or_implicit_start(self):
        new = PATH.lc_machine / 'financial_version_replays' / launcher._ADJUSTED_GENERATION
        baseline = PATH.lc_machine / 'financial_version_snapshots' / launcher._ADJUSTED_GENERATION
        with self.assertRaises(launcher.ReplayDifference):
            launcher._launch(new, baseline, self.guard)
        with self.assertRaises(launcher.ReplayDifference):
            launcher._launch(new, baseline, self.guard, adjusted=True)
        with (patch.object(launcher, '_launch') as launch, patch.object(launcher, 'run_managed') as managed,
              patch.object(launcher, '_ManualCheckpoint'), redirect_stderr(StringIO())):
            argv = ['launcher', str(new), '--baseline', str(baseline)]
            for args in [argv, [*argv, '--start-adjusted', '--prioritize'],
                         ['launcher', str(new.with_name('v4')), '--baseline', str(baseline), '--start-adjusted']]:
                with patch('sys.argv', args), self.assertRaises(SystemExit):
                    launcher.main()
            launch.assert_not_called()
            with patch('sys.argv', [*argv, '--start-adjusted']):
                self.assertEqual(launcher.main(), 1)
            self.assertEqual(launch.call_args.args[:2], (new, baseline))
            self.assertTrue(launch.call_args.kwargs['adjusted'])
            managed.assert_not_called()
        self.assertFalse(new.exists())

    def test_manual_mount_has_independent_original_and_no_v4_fallback(self):
        from hashlib import sha256

        baseline = self.original.with_name(launcher._ADJUSTED_GENERATION + '_snap') / launcher._ADJUSTED_GENERATION
        for layer in ('data', 'interim', 'results'):
            (baseline / layer).mkdir(parents=True)
        (baseline / 'snapshot-id').write_text('fresh')
        (baseline / 'formula.sqlite').write_bytes(b'ledger')
        self.root.mkdir()
        policy = dict(self.policy, differences={}, snapshot='fresh', formula_sha256=sha256(b'ledger').hexdigest())
        (self.root / 'comparison.json').write_text(json.dumps(policy))
        with (patch.object(launcher, '_checkout_mounts', return_value=()),
              patch('src.data.download.tushare.basic.financial_history.indicator_import_receipts', return_value=())):
            command = launcher._isolated_command(self.root, baseline, self.base, 'bwrap')
            i = command.index(str(launcher._ADJUSTED_BASE / 'data'))
            self.assertEqual(command[i-2:i], ['--ro-bind', str(baseline / 'data')])
            self.assertIn('--start-adjusted', command)
            baseline.rename(baseline.with_name('v4'))
            with self.assertRaisesRegex(launcher.ReplayDifference, 'managed generation'):
                launcher._isolated_command(self.root, baseline.with_name('v4'), self.base, 'bwrap')

    def test_price_factors_only_after_values(self):
        groups = job._full_groups()
        self.assertTrue({'anndt_phigh', 'pead_aog'} <= set(groups['values']))
        self.assertEqual(len(set(adj.PRICE_FACTORS)), len(adj.PRICE_FACTORS))
        for name in adj.PRICE_FACTORS:
            self.assertEqual(job.FactorCalculator.get(name).factor_name, name)
        book = self.ledger('inventory')
        with (patch.object(CALENDAR, 'updated', return_value=self.days[-1]),
              patch.object(job, '_formula_pending', return_value=({}, {})),
              patch.object(job, 'formula_carry_identity', return_value={}),
              patch.object(job.financial_returns, 'statistics_inventory', return_value={}),
              patch.object(job, 'progress'), patch.object(job.Logger, 'info'),
              patch.object(DB, 'dates') as trading, patch.object(job.FactorCalculator, 'get') as factor):
            trading.return_value.slice.return_value = self.days
            factor.return_value.stored_dates.return_value = self.days
            factor.return_value.final_date = self.days[-1]
            factor.return_value.update_calendar.slice.return_value = self.days
            job._full_inventory(book, adjusted=True)
        manifest = book.read('scope', 'manifest')
        assert manifest is not None
        groups = manifest['groups']
        self.assertTrue(set(adj.PRICE_FACTORS).issubset(groups['components']))
        self.assertTrue(set(adj.PRICE_FACTORS).isdisjoint(groups['values']))
        self.assertEqual(sum(map(len, groups.values())), len(manifest['values']))
        self.assertTrue(job._matches_adjusted_inventory(manifest))
        manifest['values']['anndt_phigh'].append(self.days[-1])
        self.assertFalse(job._matches_adjusted_inventory(manifest))

    def test_exact_union_of_windows(self):
        path = adj._source(self.original, 'exposure', 'alpha158', self.days[62])
        path.parent.mkdir(parents=True)
        path.touch()
        path.with_name(f'alpha158.{self.days[63]}.feather').touch()
        targets = adj._targets(self.original, self.days, {self.days[0], self.days[2]})
        self.assertEqual(targets['trade/5day'], self.days[:7])
        self.assertEqual(targets['trade/20day'], self.days[:22])
        self.assertEqual(targets['trade/adjprice'], self.days)
        self.assertEqual(targets['exposure/alpha158'], [self.days[62]])

    def test_holding_label_across_physical_bse_symbol_change(self):
        from src.data.loader import DATAVENDOR, TRADE, RISK
        from src.data.util.stock_info import INFO

        dates = [20250930, 20251009, 20251010, 20251013, 20251014, 20251015]
        self.enterContext(patch.object(CALENDAR, 'update_to', return_value=dates[-1]))
        for loader in (TRADE, RISK):
            loader.clear_all()
            self.addCleanup(loader.clear_all)
        for i, d in enumerate(dates):
            sid = 837821 if not i else 920821
            DB.save(pd.DataFrame({'secid': [sid], 'close': [10. + i]}),
                    'trade', 'adjprice', d, vb_level='never')
            DB.save(pd.DataFrame({'secid': [920821], 'resid': [.4 if not i else .01]}),
                    'models', 'tushare_cne5_res', d, vb_level='never')
        with (patch.object(DATAVENDOR, 'get_list_day_price', return_value=pd.DataFrame()),
              patch.object(INFO, 'mask_list_dt', side_effect=lambda data: data)):
            result = job.ClassicLabelsUpdater.calculate(20250929, 5, True, residual_policy=job.ResidualPolicy.HOLDING)
        assert result is not None
        self.assertEqual(result.secid.tolist(), [920821])
        self.assertAlmostEqual(result.rtn_lag1_5.item(), .5)
        self.assertAlmostEqual(result.res_lag1_5.item(), .05)

    def test_residual_identity_catches_flat_return_at_mapped_traded_security(self):
        names = job.Const.Factor.RISK.common
        exposure = pd.DataFrame(0., index=pd.Index([920821, 2, 3], name='secid'), columns=names)
        exposure['market'] = 1.
        coef = pd.DataFrame(dict(factor_name=names, coef=[.01 if n == 'market' else 0. for n in names]))
        quotes = pd.DataFrame(dict(secid=[2, 920821], volume=[0., 1.], pctchange=[np.nan, -27.9576]))
        resid = pd.DataFrame(dict(resid=[-.289576, -.01, -.01]), index=exposure.index)
        with patch.object(DB, 'load', return_value=quotes):
            job._verify_residual_returns(20250407, exposure, coef, resid)
            resid.loc[920821, 'resid'] = -.01
            with self.assertRaisesRegex(ValueError, 'mismatch.*920821'):
                job._verify_residual_returns(20250407, exposure, coef, resid)
            quotes.loc[0, 'secid'] = 920821
            with self.assertRaisesRegex(ValueError, 'keys'):
                job._verify_residual_returns(20250407, exposure, coef, resid)

    def test_all_label_families_mature_without_reusing_raw_columns(self):
        dates = self.days[:23]
        ledger = self.ledger('labels')
        with (patch.object(job, 'DATAVENDOR') as vendor,
              patch.object(CALENDAR, 'range', return_value=dates),
              patch.object(job, '_publish') as publish,
              patch.object(job, 'show_progress'),
              patch.object(job.ClassicLabelsUpdater, 'calculate', return_value=pd.DataFrame({'secid': [1], 'rtn': [.1]}))):
            vendor.RISK.get_exret.side_effect = lambda a, b: dates[dates.index(a):dates.index(b) + 1]
            self.assertTrue(job._adjusted_labels(ledger, dates, dates[-1]))
            self.assertTrue(job._adjusted_labels(ledger, dates, dates[-1]))
            with self.assertRaisesRegex(ValueError, 'changed residual policy'):
                job._adjusted_labels(ledger, dates, dates[-1], job.ResidualPolicy.HOLDING)
            self.assertEqual(len(ledger.read('scope', 'labels') or {}), 13)
            expected = {(key, day) for days, lag, _, key in job.ClassicLabelsUpdater.label_jobs()
                        for day in dates[:-(days + int(lag))]}
            self.assertEqual(publish.call_count, len(expected))
            self.assertEqual({call.args[-2:] for call in publish.call_args_list}, expected)
            with self.assertRaisesRegex(ValueError, 'regression'):
                job._adjusted_labels(ledger, dates[1:], dates[-1])

    def test_missing_or_unadmitted_shadow_cannot_pass_as_frozen_input(self):
        day = self.days[0]
        scope = {'targets': {'trade/day': [day], 'trade/adjprice': [day]}}
        launcher._check_adjusted_layer(self.root, self.db, scope, complete=False)
        with self.assertRaisesRegex(launcher.ReplayDifference, 'trade/day'):
            launcher._check_adjusted_layer(self.root, self.db, scope, complete=True)
        for table, key, date in [('trade', 'day', day), ('trade', 'adjprice', day),
                                 ('information', 'list_day_price', None)]:
            path = DB.DBPath.PathExact(table, key, date)
            self.assertTrue(path.is_relative_to(self.root))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'data')
            self.db.execute('INSERT INTO publications VALUES (?, ?, NULL)',
                            (launcher._upper_path(path), json.dumps(launcher._publication_contents(path))))
        launcher._check_adjusted_layer(self.root, self.db, scope, complete=True)
        DB.DBPath.PathExact('trade', 'day', self.days[1]).touch()
        with self.assertRaisesRegex(launcher.ReplayDifference, 'trade/day'):
            launcher._check_adjusted_layer(self.root, self.db, scope, complete=False)

    def test_missing_approval_rows_and_dependent_receipts_block_acceptance(self):
        day = self.days[0]
        scope = dict(review_asof=20270101, supplement='digest', plan='frozen',
                     delta={str(day): [1]}, targets={'trade/day': [day]})
        plan = dict(groups={'components': list(adj.PRICE_FACTORS)})
        ledger_path = self.base / 'ledger.sqlite'
        db = self.enterContext(closing(sqlite3.connect(ledger_path)))
        ledger = Repair(db, self.guard, 0, revision=f'{job.REVIEWED_REPLAY}_adjfactor', scoped=True)
        ledger.mark('scope', 'inputs', dict(through=day, review_asof=20270101, supplement='digest', plan='frozen'))
        ledger.mark('complete', 'adjfactor')
        published = {launcher._upper_path(DB.DBPath.PathExact('trade', 'day', day))}
        with self.assertRaisesRegex(launcher.ReplayDifference, 'quote deltas'):
            audit._downstream(ledger_path, published, plan, [day], full_cne5=True, adjustment=scope)
        ledger.mark('quote_delta', str(day), [1])
        with self.assertRaisesRegex(launcher.ReplayDifference, 'adjfactor/rebuilt'):
            audit._downstream(ledger_path, published, plan, [day], full_cne5=True, adjustment=scope)
        ledger.mark('rebuilt', f'trade/day/{day}')
        with self.assertRaisesRegex(launcher.ReplayDifference, 'downstream publication'):
            audit._downstream(ledger_path, set(), plan, [day], full_cne5=True, adjustment=scope)

    def test_multi_day_factor_carry_never_crosses_security(self):
        frame = pd.DataFrame(dict(secid=[1, 2], date=[1, 1], adjfactor=[5., np.nan], open=2., high=2., low=2.,
                                  close=2., vwap=2., amount=2., volume=1., turn_tt=0., turn_fl=0., turn_fr=0., pctchange=0.))
        with patch.object(CALENDAR, 'trailing', return_value=[1]), patch.object(DB, 'load', return_value=frame):
            bars = nday_kline(1, 5)
        self.assertEqual(bars.close.tolist(), [10., 2.])
