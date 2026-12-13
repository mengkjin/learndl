"""Exercise the new maintenance ledgers without touching production outputs."""
from __future__ import annotations

from contextlib import closing, nullcontext
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.automation.maintenance_jobs import financial_filings as source, financial_replay as job
from src.automation.maintenance_work import _continuous, _remaining

__all__ = []


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.db = self.enterContext(closing(sqlite3.connect(':memory:')))
        self.guard = Mock()
        self.path = Path(self.enterContext(TemporaryDirectory())) / 'data.feather'
        self.path.touch()

    def test_independent_job_identity_and_registered_factors(self):
        jobs = _continuous()
        new = {'financial_filings', 'financial_replay', 'financial_fcfe_2026q3'}
        existing = {j.key: ('complete', '', 0) for j in jobs if j.identity not in new}
        ready = _remaining(jobs, existing)
        self.assertEqual([j.identity for j in jobs if ready.get(j.key) == 0], ['financial_filings'])
        existing[jobs[0].key] = ('complete', '', 0)
        ready = _remaining(jobs, existing)
        self.assertEqual({j.identity for j in jobs if ready.get(j.key) == 0}, new - {'financial_filings'})
        inventory = [name for names in job._groups(False).values() for name in names]
        self.assertEqual(len(inventory), len(set(inventory)))
        self.assertEqual(len(job._groups(True)['values']), 6)
        self.assertTrue(set(job._groups(True)['values']) <= set(inventory))
        self.assertTrue(set(job._INPUTS) <= set(inventory))
        self.assertTrue({name for dep in job._INPUTS.values() for name in dep} <= set(inventory))
        self.assertTrue({'liab_equ', 'exret_std12m', 'exret_std1m', 'mom_aaa'} <= set(inventory))
        for name in inventory:
            self.assertEqual(job.FactorCalculator.get(name).factor_name, name)
        self.assertNotIn('inday_regain_conf_persist', inventory)
        self.assertNotIn('dtop_stability', inventory)

    def test_period_receipts_survive_interruption_and_skip_completed_stages(self):
        plan = {'recent': [('cashflow', 20250630), ('balance', 20250630)],
                'history': [('indicator', 20221231)], 'auxiliary': [('mainbz', 20251231)]}
        table = Mock()
        table.path_exact.return_value = self.path
        data = pd.DataFrame(dict(secid=[1]))
        with (patch.object(source, '_targets', return_value=plan) as inventory,
              patch.object(source.DB, 'DBPath', return_value=table),
              patch.object(source, 'TS', Mock()), patch.object(source, 'fetch_period', return_value=data),
              patch.object(source, 'publish_period', side_effect=[True, False, True, True, True]) as publish):
            self.assertEqual(source._execute(self.db, self.guard, 0)[0], 'waiting on data')
            self.assertEqual(source._execute(self.db, self.guard, 0)[0], 'complete')
            self.assertEqual(source._execute(self.db, self.guard, 0)[0], 'complete')
            self.assertEqual([c.args[0] for c in publish.call_args_list],
                             ['cashflow', 'balance', 'balance', 'indicator', 'mainbz'])
            self.assertEqual(inventory.call_count, 3)

    def test_wait_for_provider_before_freezing_fcfe(self):
        upstream = pd.DataFrame(dict(secid=range(100), fcfe=np.nan))
        with (patch.object(job.DB, 'load', return_value=upstream), patch.object(job, '_freeze') as freeze):
            self.assertEqual(job._execute(self.db, self.guard, 0, job._FCFE)[0], 'waiting on data')
            freeze.assert_not_called()

    def test_restart_only_writes_changed_dates_and_keeps_downstream_intent(self):
        name = 'ratio_cash'
        dates = [20250829, 20250901]
        scope = {'groups': {'values': [name]}, 'values': {name: dates}}
        factor = Mock(factor_name=name, db_src='stock_factor', db_key=name, category1='quality')
        factor.target_path.return_value = self.path
        factor.return_value = pd.DataFrame({'secid': [1, 2], name: [2., 3.]})
        old = {day: pd.DataFrame({'secid': [1, 2], name: [2., 3.]}) for day in dates}
        old[dates[0]].loc[1, name] = np.nan
        factor.load_factor.side_effect = lambda day: old[day].copy()
        factor.validate_value.side_effect = lambda frame, *a, **kw: frame

        def replace(frame, src, key, day, guard):
            self.assertFalse(guard)
            old[day] = frame
            raise InterruptedError()

        with (patch.object(job, '_freeze', return_value=scope) as freeze,
              patch.object(job.FactorCalculator, 'get', return_value=factor),
              patch.object(job.Repair, 'publish', side_effect=replace) as publish,
              patch.object(job, '_model_dates', return_value=[]),
              patch.object(job, '_stats') as stats,
              patch.object(job.DataBlock, 'preprocess_lock', side_effect=lambda *_: nullcontext()),
              patch.object(job.DataBlock, 'path_preprocess', return_value=self.path),
              patch.object(job.DataBlock, 'preprocess_dates', return_value=np.array(dates)),
              patch.object(job, 'rebuild_block', return_value=True) as rebuild):
            with self.assertRaises(InterruptedError):
                job._execute(self.db, self.guard, 0, job._REVISION)
            for _ in range(2):
                self.assertEqual(job._execute(self.db, self.guard, 0, job._REVISION)[0], 'complete')
            publish.assert_called_once()
            freeze.assert_called_once()
            stats.assert_called_once()
            self.assertEqual(stats.call_args.args[2], {name: dates[:1]})
            self.assertEqual([c.kwargs['repair_dates'] for c in rebuild.call_args_list], [{dates[0]}] * 2)
            self.assertEqual(factor.call_count, 3)

    def test_changed_exposure_only_propagates_to_next_regression_and_its_window(self):
        day = 20250829
        targets = {('exp',): [day], ('coef', 'res'): [day, 20250901], ('cov', 'spec'): [20250901, 20281101]}
        frame = pd.DataFrame(dict(secid=[1], leverage=0., earnings_yield=0., growth=0.))
        model = Mock(START_DATE=20050101)
        model.calc_leverage.return_value = pd.Series([1.], index=[1])
        model.calc_earnings_yield.return_value = model.calc_growth.return_value = pd.Series([0.], index=[1])
        model.calc_model.return_value = frame, frame
        def stored(keys, first):
            if keys in (('exp',), ('coef', 'res')):
                self.assertEqual(first, 20050101)
            return targets[keys]

        with (patch.object(job, '_freeze', return_value={'groups': {}, 'values': {}}),
              patch.object(job, '_model_dates', side_effect=stored),
              patch.object(job, 'TuShareCNE5_Calculator', return_value=model),
              patch.object(job, '_publish'), patch.object(job.DB, 'load', return_value=frame),
              patch.object(job.DB, 'dates', return_value=[]),
              patch.object(job.CALENDAR, 'trailing', side_effect=lambda d, *_: [d]),
              patch.object(job.DataBlock, 'path_preprocess', return_value=self.path.with_suffix('.mmap'))):
            self.assertEqual(job._execute(self.db, self.guard, 0, job._REVISION)[0], 'complete')
            model.calc_model.assert_called_once_with(20250901)
            model.calc_common_risk.assert_called_once_with(20250901)
            model.calc_specific_risk.assert_called_once_with(20250901)

    def test_residual_label_window_and_unchanged_close_returns(self):
        ledger = job.Repair(self.db, self.guard, 0)
        frame = pd.DataFrame(dict(secid=[1], rtn_lag1_5=[.05], res_lag1_5=[.02]))
        dates = [20250821, 20250822, 20250825, 20250826, 20250827, 20250828, 20250829, 20250901]
        with patch.object(job.DB, 'dates', return_value=dates):
            self.assertEqual(job._label_dates([20250901], 5, True, 'ret5_lag'), dates[1:-1])
        ledger.mark('scope', 'labels', {'ret5_lag': [5, True, [20250822]]})
        with (patch.object(job.DB, 'load', return_value=frame),
              patch.object(job.DATAVENDOR.RISK, 'get_exret', return_value=pd.DataFrame({1: [.01] * 6})) as load,
              patch.object(job, '_publish') as publish):
            for _ in range(2):
                self.assertTrue(job._labels(ledger, self.guard, [20250901]))
            load.assert_called_once_with(20250825, 20250901)
            publish.assert_called_once()
            np.testing.assert_allclose(frame['res_lag1_5'], [.06])
            self.assertEqual(frame.at[0, 'rtn_lag1_5'], .05)
            self.assertTrue(ledger.read('label_writes', 'ret5_lag/20250822'))

    def test_announcement_residuals_require_complete_window_at_cutoff(self):
        from src.res.factor.defs.stock.level0.behavior.behavior_anndt import _after_announcement

        reports = pd.DataFrame(dict(secid=[1], end_date=20250630, td_backward=20250825))
        quotes = pd.DataFrame(dict(secid=1, date=[20250826, 20250827, 20250828], resid=[1., 2., 3.]))
        with (patch.object(job.DATAVENDOR.IS, 'get_ann_dt', return_value=reports.set_index(['secid', 'end_date'])),
              patch.object(job.DATAVENDOR.RISK, 'get_exret', return_value=quotes.set_index(['date', 'secid'])) as get):
            self.assertTrue(_after_announcement(20250825, 1).empty)
            self.assertTrue(_after_announcement(20250827, 3).empty)
            get.assert_not_called()
            self.assertEqual(_after_announcement(20250828, 3).loc[1], 6.)
            get.assert_called_once_with(20250826, 20250828, pivot=False)

    def test_residual_cache_and_disk_have_identical_security_index(self):
        model = job.TuShareCNE5_Calculator()
        stored = pd.DataFrame({'secid': [600816, 920107], 'resid': [.1, .2]})
        hot = stored.set_index('secid')
        model.resid.add(hot, 20050105)
        with patch.object(job.DB, 'load', return_value=stored):
            cold = model.get_resid(20050104, True)
            pd.testing.assert_frame_equal(cold, hot)
            self.assertEqual(model.calc_specific_risk(20050104).secid.tolist(), stored.secid.tolist())
            mixed = pd.concat([cold, model.get_resid(20050105, True)]).reset_index()
            self.assertEqual(mixed.secid.tolist(), [600816, 920107] * 2)
