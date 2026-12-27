"""Verify bounded vendor profit selection and panel refresh at listing."""
from __future__ import annotations

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.loader import financial_data as fin
from src.data.loader import financial_earnings as earnings

__all__ = []


class ReviewedEarningsTest(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame(dict(
            secid=1205, ts_code='001205.SZ', report_type='1', comp_type='1', update_flag='1',
            f_ann_date='20210114', ann_date=['20210114', '20180424'], total_profit=10., n_income=8.,
            operate_profit=11., total_revenue=100., n_income_attr_p=8., basic_eps=.1,
            ebit=[12., 9.], ebitda=[13., 10.],
        ))
        self.key = (1205, 20171231, 20210114)
        self.cash = pd.DataFrame()

    def register(self, rule='latest', pick=0, cash_rows=()):
        review = earnings.earnings_review()
        digests = [earnings._row_digest(row) for row in self.rows.to_dict('records')]
        decision = replace(review.decisions[self.key], rule=rule, chosen=digests[pick], alternate=digests[1 - pick],
                           cash_rows=cash_rows)
        self.enterContext(patch.dict(review.decisions, {self.key: decision}))

    def query(self, rows, field='ebit', date=20210513):
        source = rows.assign(end_date=20171231).set_index('end_date')
        with (patch.object(fin.IS, 'gets', return_value=source),
              patch.object(fin.CF, 'get', return_value=self.cash),
              patch.object(fin.INDI, 'get', return_value=pd.DataFrame()),
              patch.object(fin.IS, 'get', return_value=rows),
              patch.object(fin, '_warn_pit_conflict')):
            raw = fin._prepare_filings(fin.IS, (20171231,), 'income', field)
            selected = fin._select_pit_rows(raw, field, date, 'income')
        key = self.key[:2]
        if key in selected.attrs['financial_pit_blocked']:
            self.assertTrue(pd.isna(selected.at[key, field]))
            return None
        return selected.at[key, field]

    def test_review_counts_and_listing_cutoff(self):
        baseline = earnings.earnings_baseline()
        self.assertEqual(len(baseline.effective), 422)
        self.assertEqual(len(baseline.decisions), 231)
        self.assertEqual(baseline.digest, '1699e9c9dba4c831301993199405a933857eae5d0ada990a6bd666edc1b00e3d')
        review = earnings.earnings_review()
        self.assertNotEqual(baseline.digest, review.digest)
        self.assertEqual(len(review.decisions), 236)
        self.assertEqual(review.effective, baseline.effective | {
            'income/ebit/301380/20151231/20171108': 20221025,
            'income/ebitda/301380/20151231/20171108': 20221025,
            'income/ebit/301380/20161231/20171108': 20221025,
            'income/ebitda/301380/20161231/20171108': 20221025,
            'income/ebit/688067/20151231/20170519': 20210616,
            'income/ebitda/688373/20210331/20220719': 20220805,
            'income/ebit/920168/20171231/20180328': 20260226,
        })
        self.assertNotIn('income/ebit/2839/20220930/20221029', review.effective)
        self.register()
        self.assertIsNone(self.query(self.rows, date=20210512))
        self.assertEqual(self.query(self.rows.iloc[::-1]), 12.)
        self.assertEqual(self.query(self.rows, 'ebitda'), 13.)
        with fin.financial_replay_v2_inputs():
            self.assertIsNone(self.query(self.rows))

    def test_rank_snapshot_switches_on_listing_without_new_filing(self):
        days = pd.Index([20210512, 20210513])
        with (patch.object(fin.CALENDAR, 'qe_trailing', return_value=[20171231]),
              patch.object(fin, '_disclosure_dates', return_value=np.array([20210114])),
              patch.object(fin, '_latest_observation', side_effect=lambda e, m, day: pd.Series({1205: day}))):
            panel = fin.FinData.latest_panel('is@ebit@ttm', days)
        self.assertLess(panel.to_numpy(dtype=int)[0, 0].item(), 20210513)
        self.assertEqual(panel.iloc[1, 0], 20210513)

    def test_projection_cannot_hide_source_changes_or_an_extra_row(self):
        self.register()
        self.assertIsNone(self.query(self.rows.assign(basic_eps=[.1, .2])))
        self.assertIsNone(self.query(self.rows.assign(ebitda=[13., 15.])))
        self.assertIsNone(self.query(pd.concat([self.rows, self.rows.iloc[:1]])))
        self.assertEqual(self.query(self.rows.iloc[1:]), 9.)

    def test_correction_and_explicit_withdrawal_take_precedence(self):
        self.register()
        change = self.rows.iloc[:1].assign(f_ann_date='20210514', ebit=22.)
        combined = pd.concat([self.rows, change])
        self.assertEqual(self.query(combined), 12.)
        self.assertEqual(self.query(combined, date=20210514), 22.)
        withdrawal = self.rows.iloc[:1].assign(update_flag='99', ebit=float('nan'))
        self.assertIsNone(self.query(pd.concat([self.rows, withdrawal])))

    def test_same_version_blank_does_not_override_earlier_actual_disclosure(self):
        self.rows.loc[0, ['ebit', 'ebitda']] = float('nan')
        self.register('complement', 1)
        self.assertEqual(self.query(self.rows), 9.)
        earlier = self.rows.iloc[1:].assign(f_ann_date='20180424')
        self.assertIsNone(self.query(pd.concat([self.rows, earlier])))
        self.assertIsNone(self.query(self.rows.assign(update_flag=['1', '0'])))

    def test_prelisting_extension_requires_same_version_cash_witnesses(self):
        self.rows.loc[0, ['ebit', 'ebitda']] = float('nan')
        self.cash = pd.DataFrame(dict(
            ts_code='001205.SZ', report_type='1', comp_type='1', ann_date=['20180424', '20210114'],
            f_ann_date='20210114', update_flag='1', depr_fa_coga_dpba=.75, amort_intang_assets=.25,
        ))
        digests = tuple(sorted(earnings._row_digest(row) for row in self.cash.to_dict('records')))
        self.register('complement', 1, digests)
        self.assertIsNone(self.query(self.rows, date=20210512))
        self.assertEqual(self.query(self.rows.iloc[::-1]), 9.)
        self.assertEqual(self.query(self.rows, 'ebitda'), 10.)
        self.cash = pd.concat([self.cash, self.cash.assign(f_ann_date='20230101')])
        self.assertEqual(self.query(self.rows), 9.)
        self.cash.iloc[0, -1] = .3
        self.assertIsNone(self.query(self.rows))
        self.cash = self.cash.iloc[1:]
        self.assertIsNone(self.query(self.rows, 'ebitda'))

    def test_bank_requires_both_cash_copies_and_matching_provision(self):
        self.rows['assets_impair_loss'] = 6.
        self.register('bank')
        self.assertIsNone(self.query(self.rows))
        self.cash = pd.DataFrame(dict(
            ts_code='001205.SZ', report_type='1', comp_type='2', ann_date='20210114', f_ann_date='20210114',
            update_flag=['0', '1'], prov_depr_assets=6., depr_fa_coga_dpba=.5, amort_intang_assets=.25,
            lt_amort_deferred_exp=.25, use_right_asset_dep=None,
        ))
        self.assertEqual(self.query(self.rows), 12.)
        self.cash.loc[1, 'prov_depr_assets'] = 7.
        self.assertIsNone(self.query(self.rows))
