"""Regression coverage for reviewed point-in-time financial filings."""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from src.data.loader import DATAVENDOR, financial_data
from src.data.loader.financial_data import FDataAccess
from src.data.loader.financial_supplements import FinancialSupplements
from src.proj import DB, PATH

__all__ = ['FinancialSupplementsTest']

_ROOT = PATH.resource / 'default_data' / 'supplement' / 'financial'


class FinancialSupplementsTest(unittest.TestCase):
    def test_startup_balance_supplement_is_visible_from_its_announcement(self):
        period = 20191231
        row = PATH.read_json(_ROOT / 'balance' / '20191231-600816-20200430.json')['row']
        original = pd.DataFrame([
            dict(row, update_flag='1'),
            dict(row, update_flag='1', comp_type='2', money_cap=None),
            dict(row, update_flag='0', f_ann_date='20200601', money_cap=230000000.),
            dict(row, update_flag='1', secid=123, ts_code='000123.SZ', money_cap=100.),
        ])
        snapshot = original.copy()
        bs = DATAVENDOR.BS
        bs.clear_all()
        self.addCleanup(bs.clear_all)
        with patch.object(DB, 'load', side_effect=lambda _, key, day, **__: (
                original if (key, day) == ('balance', period) else pd.DataFrame())):
            loaded = bs.get(period, 'balance', rename_date_key='end_date')
            self.assertEqual(loaded['update_flag'].tolist(), ['1', '1', '0', '1', '99'])
            self.assertEqual(int(loaded.index[-1]), period)
            key = 600816, period
            self.assertNotIn(key, bs.acc('money_cap', 20200429, lastn=4).index)
            result = bs.acc('money_cap', 20200430, lastn=4)
            self.assertEqual(result.at[key, 'money_cap'], 222211158.60)
            self.assertEqual(result.at[(123, period), 'money_cap'], 100.)
            self.assertEqual(bs.acc('money_cap', 20200601, lastn=4).at[key, 'money_cap'], 230000000.)
        pd.testing.assert_frame_equal(original, snapshot)

    def test_indicator_supplement_preserves_original_code_and_disclosure_date(self):
        period, announced, secid = 20240630, 20240829, 302132
        row = PATH.read_json(_ROOT / 'indicator' / '20240630-302132-20240829.json')['row']
        self.assertEqual(row['ts_code'], '300114.SZ')
        original = pd.DataFrame([
            dict(row, update_flag='1'),
            dict(row, update_flag='1', ts_code='302132.SZ', fcfe=-85728135.5448),
            dict(row, update_flag='1', ann_date='20241031', fcfe=-84000000.),
            dict(row, update_flag='1', secid=123, ts_code='000123.SZ', fcfe=100.),
        ])
        indicator = DATAVENDOR.INDI
        self.addCleanup(indicator.clear_all)
        with patch.object(financial_data, '_warn_pit_conflict') as warn:
            for frame in (original, original.iloc[::-1]):
                indicator.clear_all()
                snapshot = frame.copy()
                with patch.object(DB, 'load', side_effect=lambda _, key, day, **__: (
                        frame if (key, day) == ('indicator', period) else pd.DataFrame())):
                    key = secid, period
                    self.assertNotIn(key, indicator.acc('fcfe', 20240828, lastn=4).index)
                    visible = indicator.acc('fcfe', announced, lastn=4)['fcfe']
                    self.assertEqual(visible.at[key], -85801602.4548)
                    self.assertEqual(visible.at[(123, period)], 100.)
                    self.assertEqual(indicator.acc('fcfe', 20241031, lastn=4)['fcfe'].at[key], -84000000.)
                pd.testing.assert_frame_equal(frame, snapshot)
        warn.assert_not_called()

    def test_cashflow_uses_its_actual_date_and_cannot_leak_to_another_partition(self):
        period, announced = 20240930, 20241028
        row = {'end_date': str(period), 'secid': 123, 'ann_date': '20241025',
               'f_ann_date': str(announced), 'update_flag': 99, 'n_cashflow_act': 42.}
        record = {'scope': {'end_date': period, 'secid': 123, 'ann_date': announced}, 'row': row}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            PATH.dump_json(record, root / 'cashflow' / 'reviewed.json')
            supplements = FinancialSupplements(root, {'cashflow': 'f_ann_date'})
            original = pd.DataFrame([dict(row, update_flag=1, n_cashflow_act=41.)])
            with (patch.object(FDataAccess, 'supplements', supplements),
                  patch.object(DB, 'load', return_value=original)):
                patched = DATAVENDOR.CF.data_loader(period, 'cashflow')
                self.assertEqual(patched['n_cashflow_act'].tolist(), [41., 42.])
                self.assertEqual(patched['update_flag'].tolist(), [1, 99])
                self.assertIs(DATAVENDOR.CF.data_loader(20241231, 'cashflow'), original)
                self.assertIs(DATAVENDOR.IS.data_loader(period, 'income'), original)
            self.assertEqual(supplements.append('cashflow', period, pd.DataFrame()).to_dict('records'), [row])

    def test_invalid_and_duplicate_scopes_are_rejected_during_loading(self):
        record = {'scope': {'end_date': 20240930, 'secid': 123, 'ann_date': 20241028},
                  'row': {'end_date': '20240930', 'secid': 123, 'f_ann_date': '20241025', 'update_flag': 99}}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / 'income' / 'first.json'
            PATH.dump_json(record, path)
            with self.assertRaisesRegex(ValueError, 'f_ann_date does not match'):
                FinancialSupplements(root, {'income': 'f_ann_date'})
            record['row']['f_ann_date'] = '20241028'
            record['row']['secid'] = '123'
            PATH.dump_json(record, path, overwrite=True)
            with self.assertRaisesRegex(ValueError, 'secid does not match'):
                FinancialSupplements(root, {'income': 'f_ann_date'})
            record['row']['secid'] = 123
            PATH.dump_json(record, path, overwrite=True)
            PATH.dump_json(record, path.with_name('second.json'))
            with self.assertRaisesRegex(ValueError, 'duplicate filing scope'):
                FinancialSupplements(root, {'income': 'f_ann_date'})
