"""Regression checks for bounded ci_daily pages and non-destructive quote recovery."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import hashlib
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.automation.maintenance_jobs import citic_industry as job
from src.automation.maintenance_jobs.citic_industry import _fill
from src.data.download.tushare.task.t04_index import ZXIndexDaily


class CiticRepairTest(unittest.TestCase):
    def test_page_size_stays_below_provider_cap(self):
        fetcher = Mock()
        fetcher.api = SimpleNamespace(ci_daily=object())
        fetcher.iterate_fetch.return_value = pd.DataFrame({'trade_date': ['20260105']})
        result = ZXIndexDaily.get_data(fetcher, 20260105)
        self.assertEqual(result.trade_date.tolist(), [20260105])
        fetcher.iterate_fetch.assert_called_once_with(fetcher.api.ci_daily, limit=2000,
                                                     start_date='20260105', end_date='20260105')

    def test_fill_retains_revised_prices_and_legacy_schema(self):
        old = pd.DataFrame({'trade_date': [1, 2], 'close': [1., np.nan], 'open': [np.nan, 7.],
                            'date': [np.nan, 2.]})
        new = pd.DataFrame({'trade_date': [1, 2, 3], 'close': [5., 6., 7.], 'open': [4., 5., 6.]})
        filled = _fill(old, new, 'trade_date')
        self.assertIsNotNone(filled)
        assert filled is not None
        pd.testing.assert_frame_equal(filled, pd.DataFrame({'trade_date': [1, 2, 3], 'close': [1., 6., 7.],
                                                           'open': [np.nan, 7., 6.], 'date': [np.nan, 2., 3.]}))
        self.assertIsNone(_fill(filled, new, 'trade_date'))

    def test_new_daily_key_uses_old_date_type_and_preserves_other_industries(self):
        old = pd.DataFrame({'ts_code': ['other'], 'trade_date': ['20170103'], 'close': [9.]})
        new = pd.DataFrame({'ts_code': ['citic'], 'trade_date': [20170103], 'close': [2.]})
        result = _fill(old, new, 'ts_code')
        assert result is not None
        self.assertEqual(result.trade_date.tolist(), ['20170103', '20170103'])
        self.assertEqual(result.set_index('ts_code').close.to_dict(), {'citic': 2., 'other': 9.})
        with self.assertRaises(ValueError):
            _fill(old, pd.concat([new, new]), 'ts_code')

    def test_sibling_bundle_replays_without_modifying_parent(self):
        dates = pd.bdate_range('2017-01-03', periods=2319).strftime('%Y%m%d').astype(int).to_numpy()
        self.enterContext(patch.object(job.CALENDAR, 'range', return_value=dates))
        flags = np.zeros(len(dates))
        flags[1:15] = 1
        event = pd.DataFrame({'date': dates, job.EVENT: flags})
        names = ['other', job.EVENT, job.EVENT+'__valid', job.EVENT+'__age', job.EVENT+'__age__valid']
        with TemporaryDirectory() as temp, patch.object(job.DB, 'load', return_value=event):
            parent = Path(temp) / 'frozen'
            parent.mkdir()
            data = np.zeros((1, len(dates), 1, len(names)), dtype=np.float32)
            data[..., 0] = 9
            np.save(parent/'factormarket.npy', data)
            np.save(parent/'dates.npy', dates)
            files = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in parent.iterdir()}
            (parent/'manifest.json').write_text(json.dumps({
                'format': 'factor-sequence-repair-2', 'version': 'frozen', 'files': files,
                'blocks': {'factormarket': {'features': names}},
            }))
            receipt = job._market(None, {'parent': parent})
            self.assertEqual(receipt, job._market(None, {'parent': parent}))
            result = np.load(Path(receipt['dataset']) / 'factormarket.npy')[0, :, 0]
            np.testing.assert_array_equal(result[:, 1], flags)
            self.assertTrue((result[:, 2] == 1).all())
            self.assertEqual(result[0, 4], 0)
            self.assertEqual(result[1, 4], 1)
            self.assertTrue((result[:, 0] == 9).all())
            np.testing.assert_array_equal(np.load(parent / 'factormarket.npy'), data)
