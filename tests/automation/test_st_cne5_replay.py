"""Exercise ST changes in the isolated CNE5 chronology using only in-memory tables."""
from __future__ import annotations

from contextlib import closing, nullcontext
import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.data.util import stock_info
from src.ops.maintenance_jobs import financial_replay as job
from src.res.risk import cne5

__all__ = []


class STCNE5Test(unittest.TestCase):
    def setUp(self):
        self.db = self.enterContext(closing(sqlite3.connect(':memory:')))
        self.guard = Mock()
        self.seed = 20250829
        self.days = [20250901, 20250902]
        self.ids = pd.Index([1, 2, 3, 4, 5, 6, 7], name='secid')
        self.baseline = pd.DataFrame(dict(
            estuniv=[1, 0, 1, 0, 1, 1, 1], weight=1., market=1., leverage=np.arange(7.),
            earnings_yield=0., growth=0., residual_volatility=0., estate=1.,
        ), index=self.ids)
        self.tables = {d: self.baseline.copy() for d in [self.seed, *self.days]}
        self.info = Mock()
        self.info.get_st.return_value = pd.DataFrame({'secid': [2]})
        self.info.get_data_exclusions.return_value = pd.DataFrame({'secid': [1, 3]})
        trade = Mock()
        trade.get_trd.return_value = pd.DataFrame(dict(
            secid=self.ids, status=1, volume=[0, 1, 1, 1, 1, 1, 1], pctchange=np.arange(7.) ** 2,
        ))
        vendor = Mock(INFO=self.info, TRADE=trade)
        self.enterContext(patch.object(job, 'DATAVENDOR', vendor))
        self.enterContext(patch.object(cne5, 'DATAVENDOR', vendor))
        self.enterContext(patch.object(job, 'active_financial_versions', return_value=object()))
        self.use_history = self.enterContext(patch.object(stock_info, 'use_st_history', return_value=nullcontext()))
        self.check = self.enterContext(patch.object(job, 'compare_values', autospec=True))
        self.enterContext(patch.object(job, '_model_dates', return_value=self.days))
        self.enterContext(patch.object(job.DB, 'load', side_effect=lambda src, key, d: self.tables[d].reset_index()))
        self.published = []

        def publish(ledger, frame, src, key, day):
            self.published.append((key, day))
            if key == 'tushare_cne5_exp':
                self.tables[day] = frame.copy()

        self.enterContext(patch.object(job, '_publish', side_effect=publish))
        common = ['market', 'leverage', 'earnings_yield', 'growth', 'residual_volatility']
        risk = SimpleNamespace(common=[*common, 'estate'], style=common[1:], indus=['estate'], list_days=30)
        self.enterContext(patch.object(job, 'Const', SimpleNamespace(Factor=SimpleNamespace(RISK=risk))))
        self.info.get_indus.return_value = pd.DataFrame({'indus': 'estate'}, index=self.ids[:-1])
        self.enterContext(patch.object(cne5, 'Const', SimpleNamespace(Factor=SimpleNamespace(RISK=risk))))
        # Avoid the production directory creation in the calculator constructor.
        self.model = object.__new__(cne5.TuShareCNE5_Calculator)
        self.model.START_DATE = self.days[0]
        self.model.strict_history = False
        for name in ('exposure', 'estuniv', 'coef', 'resid', 'ind_grp', 'ind_exp'):
            setattr(self.model, name, cne5.DateDfs())
        self.enterContext(patch.object(job, 'TuShareCNE5_Calculator', return_value=self.model))
        self.model.style = cne5.DateSeriesDict()
        for name in common[1:]:
            self.enterContext(patch.object(self.model, 'calc_' + name, return_value=self.baseline[name]))
        self.enterContext(patch.object(self.model, 'calc_common_risk', return_value=self.baseline))
        self.enterContext(patch.object(self.model, 'calc_specific_risk', return_value=self.baseline))
        self.info.get_desc.return_value = pd.DataFrame({'delist_dt': 99991231}, index=self.ids)
        self.info.get_list_dt.return_value = pd.DataFrame({'list_dt': 20100101}, index=self.ids)
        trade.get_val.side_effect = lambda d, fields: pd.DataFrame(dict(
            secid=self.ids[::-1], date=int(d), total_mv=1e8, circ_mv=2e8,
        ))

    def ledger(self, name='exposure'):
        return job.Repair(self.db, self.guard, 0, revision=name, scoped=True)

    def replay(self):
        return job._risk_stages(self.guard, lambda name, run: run(self.ledger(name)), self.ledger,
                                inherit_legacy=False, full_through=self.days[-1])

    def test_wls_uses_corrected_seed_and_previous_day_even_after_interrupted_write(self):
        self.model.exposure.add(self.baseline.copy(), self.days[0])
        interrupted = False

        def interrupt(**position):
            nonlocal interrupted
            if not interrupted and position.get('item') == f'{self.days[1]}/regression':
                interrupted = True
                raise InterruptedError

        self.guard.side_effect = interrupt
        with self.assertRaises(InterruptedError):
            self.replay()
        self.assertEqual(self.replay(), set(self.days))
        self.use_history.assert_called_with(self.days[-1])
        self.assertEqual(self.check.call_count, 6)
        self.assertEqual({call.args[1] for call in self.check.call_args_list},
                         {'cne5_estuniv', 'cne5_weight', 'cne5_estate'})
        self.assertEqual(len(self.published), 10)
        self.assertFalse(any(day == self.seed for _, day in self.published))
        pd.testing.assert_frame_equal(self.tables[self.seed], self.baseline)
        for prev, day in zip([self.seed, self.days[0]], self.days):
            self.assertEqual(self.ledger().read('st_sample', str(day)), dict(
                exposure=prev, rows=7, size=4, added=[] if prev == self.seed else [2, 4],
                removed=[] if prev == self.seed else [3], skipped=[7],
            ))
            delta = self.ledger().read('st_estuniv', str(day))
            assert delta is not None
            self.assertEqual(delta['unclassified'], [7])
            self.assertEqual(delta['removed'], [1, 3])
            self.assertEqual(delta['weight_differences'], 7)
            expected = self.baseline.assign(estuniv=[0, 1, 0, 1, 1, 1, 1], weight=2.)
            expected.loc[7, 'estate'] = 0.
            pd.testing.assert_frame_equal(self.tables[day], expected)
        self.replay()
        self.assertEqual(len(self.published), 10)

    def test_missing_seed_bootstraps_inside_st_scope_without_publication(self):
        self.tables[self.seed] = pd.DataFrame()
        self.replay()
        self.assertEqual(self.ledger().read('st_sample', str(self.days[0])), dict(
            exposure=self.seed, size=4, rows=7, added=[], removed=[], skipped=[7],
        ))
        self.assertFalse(any(day == self.seed for _, day in self.published))

    def test_reject_stale_regression_input_before_wls(self):
        def inject(**position):
            if position.get('item') == f'{self.days[1]}/regression':
                self.model.exposure.add(self.baseline.copy(), self.days[0])

        self.guard.side_effect = inject
        with self.assertRaisesRegex(ValueError, 'Unverified CNE5 exposure'):
            self.replay()
        self.assertNotIn(('tushare_cne5_coef', self.days[1]), self.published)

    def test_reject_unreviewed_financial_difference_or_changed_resume_input(self):
        self.check.side_effect = ValueError('unreviewed financial difference')
        with self.assertRaisesRegex(ValueError, 'unreviewed financial difference'):
            self.replay()
        self.assertNotIn(('tushare_cne5_exp', self.days[0]), self.published)
        self.check.side_effect = None
        self.replay()
        changed = self.tables[self.days[0]].copy()
        changed.loc[2, 'weight'] = 100.
        with self.assertRaisesRegex(ValueError, 'estimation input changed'):
            job._record_exposure(self.ledger(), self.days[0], changed, self.baseline)

    def test_missing_or_duplicate_estimation_keys_block_publication(self):
        for bad in (self.baseline.drop(columns='weight'), pd.concat([self.baseline, self.baseline])):
            with self.assertRaisesRegex(ValueError, 'CNE5 estimation'):
                job._record_exposure(self.ledger(), self.days[0], bad, self.baseline)
        self.assertEqual(self.ledger().receipts('st_estuniv'), {})

    def test_prior_chronology_cannot_be_relabelled_as_st_aware(self):
        previous = dict(exposures=self.days, regressions=self.days, prior=[], inherited=[])
        self.ledger().mark('scope', 'chronology', previous)
        with self.assertRaisesRegex(RuntimeError, 'predates the full CNE5 rebuild'):
            self.replay()
        self.assertEqual(self.published, [])
        self.assertEqual(self.ledger().read('scope', 'chronology'), previous)
