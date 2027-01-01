"""Exercise CNE5 estimation and historical warmup without touching production tables."""
from __future__ import annotations

from contextlib import nullcontext
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.proj.db.basic.df_handler import dfHandler
from src.res.risk import cne5

__all__ = []


class CNE5CalculationTest(TestCase):
    def setUp(self):
        with patch.object(cne5.DB, 'path'):
            self.model = cne5.TuShareCNE5_Calculator(strict_history=True)
        self.vendor = self.enterContext(patch.object(cne5, 'DATAVENDOR'))
        self.load = self.enterContext(patch.object(cne5.DB, 'load', side_effect=AssertionError))
        self.enterContext(patch.object(cne5.DB, 'save', side_effect=AssertionError))
        self.ids = pd.Index([1, 2, 3, 4, 5, 6, 7, 8], name='secid')
        self.day = 20050104
        self.first = cne5.Const.Factor.RISK.indus[0]
        self.estimates = pd.DataFrame(dict(weight=[1.] * 6 + [0., 1.], market=1.,
                                           estuniv=[1] * 7 + [0]), index=self.ids)
        self.vendor.INFO.get_indus.return_value = pd.DataFrame(
            {'indus': self.first}, index=self.ids.drop([5]),
        )
        self.model.estuniv.add(self.estimates, 20041231)

    def test_seed_sparse_industry_estimation_and_complete_residuals(self):
        self.vendor.TRADE.get_trd.return_value = pd.DataFrame(dict(
            secid=self.ids, pctchange=[1., 2., 3., 4., 100., 50., 6., 8.], volume=[1] * 5 + [0, 1, 1],
        ))
        audit = Mock()
        with patch.object(self.model, 'get_style', side_effect=lambda d, n: pd.Series(0., index=self.ids, name=n)):
            coef, resid = self.model.calc_model(self.day, audit_sample=audit)
        exposure, _, sample = audit.call_args.args
        self.assertEqual(list(exposure.columns), ['estuniv', 'weight', *cne5.Const.Factor.RISK.common])
        self.assertEqual(exposure.loc[5, cne5.Const.Factor.RISK.indus].sum(), 0)
        self.assertEqual(sample.tolist(), [1, 2, 3, 4])
        np.testing.assert_allclose(coef.loc[coef.factor_name.eq('market'), 'coef'].to_numpy(), [.025])
        self.assertTrue(resid.index.equals(self.ids))
        np.testing.assert_allclose(resid.loc[[5], 'resid'].to_numpy(), [.975])
        np.testing.assert_allclose(resid.loc[[6], 'resid'].to_numpy(), [-.025])
        self.load.assert_not_called()

    def test_traded_return_cannot_be_silently_replaced_by_zero(self):
        self.vendor.TRADE.get_trd.return_value = pd.DataFrame(dict(
            secid=self.ids, pctchange=[np.nan, *([1.] * 7)], volume=1.,
        ))
        with (patch.object(self.model, 'get_style', side_effect=lambda d, n: pd.Series(0., index=self.ids, name=n)),
              self.assertRaisesRegex(ValueError, 'Non-finite traded')):
            self.model.calc_model(self.day)

    def test_input_validation_before_regression(self):
        traded = pd.Series(True, index=self.ids)
        frame = self.estimates.join(self.model.calc_indus(20041231))
        for value in [1., .5, np.nan]:
            frame.loc[1, cne5.Const.Factor.RISK.indus[1]] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'regression inputs'):
                self.model.regression_sample(frame, traded)
        self.vendor.INFO.get_indus.return_value = pd.DataFrame({'indus': ['unknown']}, index=[1])
        with self.assertRaisesRegex(ValueError, 'industry membership'):
            self.model.calc_indus(20041231)

    def test_rebuilt_residuals_take_precedence_and_missing_history_fails_closed(self):
        fresh = pd.DataFrame({'resid': np.arange(8.)}, index=self.ids)
        self.model.resid.add(fresh, self.day)
        self.assertIs(self.model.get_resid(self.day, read=True), fresh)
        self.load.assert_not_called()
        self.load.side_effect = None
        self.load.return_value = pd.DataFrame()
        with self.assertRaisesRegex(ValueError, 'Missing historical CNE5 residuals'):
            self.model.get_resid(20050105, read=True)
        self.load.return_value = pd.DataFrame({'secid': [1, 1], 'resid': [1., 2.]})
        with self.assertRaisesRegex(ValueError, 'residual keys'):
            self.model.get_resid(20050105, read=True)

    def test_hsigma_uses_prior_sessions_from_model_start_only(self):
        dates = np.arange(253) + self.model.START_DATE - 189
        day = int(dates[-1])
        def daily(d, fields):
            return pd.DataFrame({'date': d, 'secid': self.ids, 'pctchange': 1.})

        self.vendor.TRADE.get_trd.side_effect = daily
        for d in dates[-64:-1]:
            self.model.resid.add(pd.DataFrame({'resid': d - day}, index=self.ids), int(d))
        def describe(v, d, name, fill):
            return v.rename(name)

        with (patch.object(cne5.CALENDAR, 'trailing', return_value=dates),
              patch.object(self.model, 'descriptor', side_effect=describe) as descriptor,
              patch.object(self.model, 'get_style', return_value=pd.Series(0., index=self.ids))):
            self.model.calc_residual_volatility(day)
        self.load.assert_not_called()
        self.vendor.RISK.get_res.assert_not_called()
        hsigma, = [call.args[0] for call in descriptor.call_args_list if call.args[2] == 'hsigma']
        expected = np.std(np.arange(-63, 0) * cne5.time_weight(252, 63)[-63:], ddof=1)
        np.testing.assert_allclose(hsigma, expected)

    def test_weight_uses_normalized_valuation_without_alias_collision(self):
        day = 20230912
        secid = pd.Index([920821], name='secid')
        self.vendor.INFO.get_desc.return_value = pd.DataFrame({'delist_dt': 99991231}, index=secid)
        self.vendor.INFO.get_list_dt.return_value = pd.DataFrame({'list_dt': 20220706}, index=secid)
        self.vendor.INFO.get_data_exclusions.return_value = pd.DataFrame({'secid': []})
        self.vendor.TRADE.get_trd.return_value = pd.DataFrame({'secid': secid, 'status': 1})
        values = pd.DataFrame(dict(secid=[837821], circ_mv=[151932294.], total_mv=[2e8], date=day))
        with patch.object(cne5.CALENDAR, 'trailing', return_value=np.array([day])):
            self.vendor.TRADE.get_val.return_value = dfHandler.default_mapper(values)
            estimates = self.model.calc_estuniv(day)
            self.assertEqual(estimates.at[920821, 'estuniv'], 1)
            np.testing.assert_allclose(estimates.weight.to_numpy(), [1.51932294])
            duplicate = pd.concat([values, values.assign(secid=920821, circ_mv=1.)], ignore_index=True)
            self.vendor.TRADE.get_val.return_value = dfHandler.default_mapper(duplicate)
            with self.assertRaisesRegex(ValueError, 'Duplicate CNE5 valuations'):
                self.model.calc_estuniv(day)

    def test_pit_context_is_bound_to_each_computed_style(self):
        with (patch.object(cne5, 'financial_conflict_context', return_value=nullcontext()) as context,
              patch.object(self.model, 'calc_growth', return_value=pd.Series(1., index=self.ids))):
            self.model.get_style(self.day, 'growth')
        context.assert_called_once_with('cne5_growth', factor_day=self.day)
