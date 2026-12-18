"""Paginated Tushare fetches must resume past a page cap without skipping a page."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
from requests.exceptions import ReadTimeout, ConnectTimeout

from src.data.download.tushare.basic.fetcher import IterateFetchPageLimit , TushareIterateFetcher
from src.data.download.tushare.task.t05_mutual_fund import FundPortfolioFetcher
from src.data.download.tushare.task.t00_info import Calendar
from src.proj import Base


def _pages(n_pages: int , limit: int):
    """Return a callable that yields ``n_pages`` frames, then an empty frame."""
    def api(**kwargs) -> pd.DataFrame:
        offset = int(kwargs['offset'])
        size = int(kwargs['limit'])
        n = n_pages * limit
        return pd.DataFrame({'page': range(n), 'value': range(n)}).iloc[offset:offset+size]
    return api


class IterateFetchResumeTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)

    def _fetcher(self , api , * , limit: int = 10 , max_fetch_times: int = 3 , breakpoint: bool = True) -> TushareIterateFetcher:
        fetcher = TushareIterateFetcher(
            'IterateFetchTest' , api , limit ,
            max_fetch_times = max_fetch_times , breakpoint = breakpoint ,
            vb_level = 'never' , period = '20260630')
        fetcher.cache_root = self.tmp
        fetcher.breakpoint_path = self.tmp / 'bkpt'
        return fetcher

    def test_resume_keeps_every_page(self):
        limit , n_pages , cap = 10 , 7 , 3
        api = _pages(n_pages , limit)
        first = self._fetcher(api , limit = limit , max_fetch_times = cap)
        with self.assertRaises(IterateFetchPageLimit):
            first.fetch()

        # Reproduce the old handler, which stored next_offset one page too far.
        metadata_path = first.metadata_path
        metadata = json.loads(metadata_path.read_text())
        self.assertEqual(metadata['next_offset'] , cap * (limit - 1))
        metadata['next_offset'] = (cap + 1) * limit
        metadata_path.write_text(json.dumps(metadata))

        frames: list[pd.DataFrame] = []
        fetcher = self._fetcher(api , limit = limit , max_fetch_times = cap)
        for _ in range(5):
            try:
                frames.append(fetcher.fetch())
                break
            except IterateFetchPageLimit:
                fetcher = self._fetcher(api , limit = limit , max_fetch_times = cap)
        else:
            self.fail('paginated fetch did not finish')
        result = pd.concat(frames , ignore_index = True)
        self.assertEqual(result['page'].tolist() , list(range(n_pages * limit)))
        self.assertFalse(fetcher.breakpoint_path.exists())

    def test_no_columns_preserves_partial_pages_and_failed_offset(self):
        def api(**kwargs):
            if kwargs['offset'] == 0:
                return pd.DataFrame({'page': range(10)})
            return pd.DataFrame()
        fetcher = self._fetcher(api)
        with self.assertRaisesRegex(ValueError, 'no columns.*offset=9'):
            fetcher.fetch()
        self.assertEqual(json.loads(fetcher.metadata_path.read_text())['next_offset'], 9)
        self.assertTrue(list(fetcher.breakpoint_path.glob('bkpt.*.feather')))

    def test_valid_empty_page_keeps_schema(self):
        result = self._fetcher(_pages(0, 10)).fetch()
        self.assertTrue(result.empty)
        self.assertEqual(list(result.columns), ['page', 'value'])

    def test_all_null_page_keeps_float_values_and_missing_rows_without_warning(self):
        rows = list(enumerate([1.25, 2.5, None, None, None, 8.75, 9.75]))

        def api(offset, limit, **kwargs):
            frame = pd.DataFrame(rows[offset:offset + limit], columns=['page', 'amount']).assign(unreported=None)
            if not frame.empty and frame.amount.isna().all():
                frame['amount'] = pd.NA
            return frame

        with warnings.catch_warnings():
            warnings.simplefilter('error', FutureWarning)
            result = self._fetcher(api, limit=3, max_fetch_times=10).fetch()

        expected = api(0, len(rows))
        pd.testing.assert_frame_equal(result, expected)

    def test_api_error_retries_the_failed_offset(self):
        limit = 10

        def api(**kwargs) -> pd.DataFrame:
            offset = int(kwargs['offset'])
            if offset == 18 and not api.allow_20:
                raise RuntimeError('最多访问')
            return pd.DataFrame({'page': range(30)}).iloc[offset:offset+int(kwargs['limit'])]
        api.allow_20 = False

        fetcher = self._fetcher(api , limit = limit , max_fetch_times = 10)
        with self.assertRaises(RuntimeError):
            fetcher.fetch()

        api.allow_20 = True
        result = self._fetcher(api , limit = limit , max_fetch_times = 10).fetch()
        self.assertEqual(result['page'].tolist() , list(range(30)))

    def test_silent_cap_and_legacy_cache(self):
        data = pd.DataFrame({'page': range(19), 'null': None})
        def api(offset, limit, **kwargs):
            return data.iloc[offset:offset+min(limit, 4)]
        f = self._fetcher(api)
        f.init_path()
        f.write_metadata({'next_offset': 10, 'breakpoints': [0]})
        with self.assertRaises(IterateFetchPageLimit):
            f.fetch()
        self.assertEqual(json.loads(f.metadata_path.read_text())['next_offset'], 9)
        result = self._fetcher(api, max_fetch_times=10).fetch()
        self.assertEqual(result.page.tolist(), list(range(19)))
        self.assertIn('null', result)

    def test_offset_limit_is_not_an_ordinary_page_cap(self):
        def api(**kwargs):
            raise RuntimeError('offset不能大于100000')
        with self.assertRaisesRegex(ValueError, 'OFFSET LIMIT.*IterateFetchTest.*period.*offset=0.*partitions'):
            self._fetcher(api).fetch()

    def test_cap_without_breakpoint_still_raises(self):
        fetcher = self._fetcher(_pages(5 , 10) , breakpoint = False)
        with self.assertRaises(IterateFetchPageLimit):
            fetcher.fetch()
        self.assertFalse(fetcher.breakpoint_path.exists())

    def test_expired_breakpoint_and_stale_cache_are_removed(self):
        calls: list[int] = []

        def api(**kwargs) -> pd.DataFrame:
            offset = int(kwargs['offset'])
            calls.append(offset)
            if offset >= 10:
                return pd.DataFrame(columns=["page", "value"])
            return pd.DataFrame({'page': [offset]})

        fetcher = self._fetcher(api , limit = 10 , max_fetch_times = 1)
        with self.assertRaises(IterateFetchPageLimit):
            fetcher.fetch()
        self.assertTrue(list(fetcher.breakpoint_path.glob('bkpt.*.feather')))

        metadata = json.loads(fetcher.metadata_path.read_text())
        metadata['expiration_date'] = 0
        fetcher.metadata_path.write_text(json.dumps(metadata))

        stale = self.tmp / 'OldFetcher' / 'old_api' / 'period=20200101'
        stale.mkdir(parents = True)
        (stale / 'metadata.json').write_text(json.dumps({
            'expiration_date': 0 , 'next_offset': 10 , 'breakpoints': [0] ,
        }))
        (stale / 'bkpt.0.feather').write_bytes(b'x')

        orphan = self.tmp / 'Orphan' / 'api' / 'pages'
        orphan.mkdir(parents = True)
        orphan_file = orphan / 'bkpt.0.feather'
        orphan_file.write_bytes(b'x')
        old = os.path.getmtime(orphan_file) - 5 * 3600
        os.utime(orphan_file , (old , old))

        calls.clear()
        again = self._fetcher(api , limit = 10 , max_fetch_times = 1)
        with self.assertRaises(IterateFetchPageLimit):
            again.fetch()
        self.assertEqual(calls[0] , 0)
        self.assertFalse(stale.exists())
        self.assertFalse((self.tmp / 'OldFetcher').exists())
        self.assertFalse((self.tmp / 'Orphan').exists())
        self.assertTrue(again.breakpoint_path.joinpath('bkpt.0.feather').exists())


class FundPortfolioPageCapTest(unittest.TestCase):
    def test_get_data_continues_after_page_cap(self):
        inst = FundPortfolioFetcher(vb_level = 'never')
        done = pd.DataFrame({
            'symbol': ['000001.SZ'] ,
            'ann_date': [20260630] ,
            'end_date': [20260630] ,
        })
        inst.iterate_fetch = Mock(side_effect = [IterateFetchPageLimit('got more than 500 dfs') , done])
        with patch.object(FundPortfolioFetcher, 'api', Mock()):
            out = inst.get_data(20260630)
        self.assertEqual(inst.iterate_fetch.call_count , 2)
        self.assertIn('secid' , out.columns)
        self.assertFalse(out.empty)


class FetchFailureTest(unittest.TestCase):
    def test_direct_no_columns_rejected_but_empty_schema_allowed(self):
        fetcher = Calendar(vb_level='never')
        with self.assertRaisesRegex(ValueError, 'no columns'):
            fetcher.locked_fetch(lambda: pd.DataFrame())
        result = fetcher.locked_fetch(lambda: pd.DataFrame(columns=['cal_date']))
        self.assertEqual(list(result.columns), ['cal_date'])

    def test_timeout_is_failed_and_does_not_continue_missing_update(self):
        for error in (ReadTimeout('read timed out'), ConnectTimeout('connect timed out'), TimeoutError('timeout')):
            with self.subTest(error=type(error).__name__), patch.object(Calendar, 'update_with_retries', side_effect=error), patch.object(Calendar, 'update_missing') as missing, patch.object(Calendar, 'logger') as logger:
                self.assertEqual(Calendar.update(), Base.UpdateFlag.FAILED)
                missing.assert_not_called()
                self.assertIn('Download failed (timeout)', logger.error.call_args.args[0])
                logger.success.assert_not_called()


if __name__ == '__main__':
    unittest.main()
