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

from src.ops.maintenance_jobs import citic_industry as job
from src.ops.maintenance_jobs.citic_industry import _fill
from src.data.download.tushare.task.t04_index import ZXIndexDaily
from src.res.factor.defs.market.level0.market.event import _publication_dates, high_level_switch


class CiticRepairTest(unittest.TestCase):
    def test_market_block_checks_validity_and_trigger_dates_not_only_counts(self):
        dates = np.asarray(pd.bdate_range('2017-01-03', periods=2319).strftime('%Y%m%d'), dtype=int)
        flags = np.zeros(len(dates), dtype=int)
        flags[:14] = 1
        fresh = pd.DataFrame({'date': dates, job.EVENT: flags, 'source_valid': 1})
        with patch.object(job.CALENDAR, 'range', return_value=dates):
            job._verify_market_history(fresh, fresh)
            stale = fresh.assign(high_level_switch=np.roll(flags, 1))
            with self.assertRaisesRegex(ValueError, 'trigger dates'):
                job._verify_market_history(stale, fresh)
            invalid = fresh.copy()
            invalid.loc[15, 'source_valid'] = 0
            with self.assertRaisesRegex(ValueError, '2318 valid days'):
                job._verify_market_history(invalid, fresh)

    def test_partial_catalog_uses_local_dates_then_verified_snapshot(self):
        catalog = pd.DataFrame({'ts_code': ['CI005001.CI', 'NEW.CI', 'CI005030.CI'],
                                'list_date': ['20100421', '20240102', None]})
        self.assertEqual(_publication_dates(catalog.ts_code, catalog), {
            'CI005001.CI': 20100421, 'NEW.CI': 20240102, 'CI005030.CI': 20191129})
        with self.assertRaisesRegex(ValueError, 'UNKNOWN.CI'):
            _publication_dates(['UNKNOWN.CI'], catalog)
        conflict = catalog.iloc[:1].assign(list_date='20100422')
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            _publication_dates(catalog.ts_code, pd.concat([catalog, conflict]))

    def test_repaired_legacy_quotes_use_publication_date_and_integer_calendar(self):
        dates = pd.bdate_range('2019-10-01', periods=310).strftime('%Y%m%d').astype(int).to_numpy()
        quotes = pd.DataFrame({'trade_date': dates, 'close': 2., 'high': 3., 'low': 1., 'pct_chg': 0.})
        # The first index bar predates publication. Repair preserves its on-disk string schema.
        fresh = quotes[['trade_date', 'close']]
        repaired = _fill(fresh.iloc[:1].astype({'trade_date': str}), fresh, 'trade_date')
        assert repaired is not None
        tables = {'zx_industry': pd.DataFrame({'l1_code': ['CI005030.CI']}),
                  'index_basic': pd.DataFrame(), '000985.CSI': quotes, 'CI005030.CI': repaired}
        with (patch.object(job.DB, 'load', side_effect=lambda src, key: tables[key]),
              patch.object(job.CALENDAR, 'range', return_value=dates)):
            result = high_level_switch().calc_history(int(dates[-1]))
        expected = np.cumsum(dates >= 20191129) >= 244
        self.assertTrue(expected.any())
        np.testing.assert_array_equal(result.industry_required, expected)
        np.testing.assert_array_equal(result.source_valid, expected)
        duplicate = pd.concat([repaired, fresh.iloc[:1].assign(close=9.)])
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            high_level_switch.from_quotes(quotes, {'CI005030.CI': duplicate}, dates, {'CI005030.CI': 20191129})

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


class CiticBundleTest(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range('2017-01-03', periods=2319).strftime('%Y%m%d').astype(int).to_numpy()
        self.enterContext(patch.object(job.CALENDAR, 'range', return_value=dates))
        self.flags = np.zeros(len(dates))
        self.flags[1:15] = 1
        event = pd.DataFrame({'date': dates, job.EVENT: self.flags})
        self.enterContext(patch.object(job.DB, 'load', return_value=event))
        names = ['other', job.EVENT, job.EVENT+'__valid', job.EVENT+'__age', job.EVENT+'__age__valid']
        self.data = np.zeros((1, len(dates), 1, len(names)), dtype=np.float32)
        self.data[..., 0] = 9
        self.parent = Path(self.enterContext(TemporaryDirectory())) / 'frozen'
        self.parent.mkdir()
        np.save(self.parent / 'factormarket.npy', self.data)
        np.save(self.parent / 'dates.npy', dates)
        np.save(self.parent / 'factorseq.npy', np.arange(8))
        files = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in self.parent.iterdir()}
        (self.parent / 'manifest.json').write_text(json.dumps({
            'format': 'factor-sequence-repair-2', 'version': 'frozen', 'files': files,
            'blocks': {'factormarket': {'features': names}},
        }))

    def publish(self):
        return job._market(None, {'parent': self.parent})

    def test_sibling_bundle_replays_without_modifying_parent(self):
        receipt = self.publish()
        self.assertEqual(receipt, self.publish())
        result = np.load(Path(receipt['dataset']) / 'factormarket.npy')[0, :, 0]
        np.testing.assert_array_equal(result[:, 1], self.flags)
        self.assertTrue((result[:, 2] == 1).all())
        self.assertEqual(result[0, 4], 0)
        self.assertEqual(result[1, 4], 1)
        self.assertTrue((result[:, 0] == 9).all())
        np.testing.assert_array_equal(np.load(self.parent / 'factormarket.npy'), self.data)

    def test_corrupt_parent_member_prevents_publication(self):
        (self.parent / 'factorseq.npy').write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'factorseq.npy'):
            self.publish()
        self.assertEqual(list(self.parent.parent.iterdir()), [self.parent])

    def test_missing_reused_member_or_manifest_entry_prevents_completion(self):
        target = Path(self.publish()['dataset'])
        (target / 'factorseq.npy').unlink()
        with self.assertRaises(FileNotFoundError):
            self.publish()
        manifest = json.loads((target / 'manifest.json').read_text())
        del manifest['files']['factorseq.npy']
        (target / 'manifest.json').write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'manifest differs'):
            self.publish()
