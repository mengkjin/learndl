"""Concurrent provider calls, partial caches and atomic publication failure."""
from contextlib import ExitStack, redirect_stdout
import io
import multiprocessing
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import polars as pl

from src.data.download.other_source.rcquant import bar_min
from src.data.download.other_source.rcquant.storage import BAR_IPC, RAW_IPC, atomic_frame, require_flat_ipc, sample_size


def provider(root):
    with (root / 'calls').open('a') as stream:
        stream.write('request\n')
    return pd.DataFrame({'order_book_id': ['000001.XSHE'], 'datetime': [pd.Timestamp('2026-10-29 09:31')],
                         'total_turnover': [1.]})


def download(root, event):
    # A spawned worker mirrors the managed scripts and has its own Polars thread pool.
    with ExitStack() as patches:
        patches.enter_context(patch.object(bar_min, 'RQ_PATH', root))
        patches.enter_context(patch.object(bar_min.RQInitializer, 'init', return_value=True))
        patches.enter_context(patch.object(bar_min, 'rcquant_instrument_list',
                                           return_value=pd.DataFrame({'code': ['000001.XSHE'], 'is_active': [True]})))
        patches.enter_context(patch.object(bar_min, '_save_bar', return_value=True))
        patches.enter_context(patch.object(bar_min, 'rq_get_price', side_effect=lambda *a, **kw: provider(root)))
        updater = bar_min.RcquantMinBarDownloader(indent=0, vb_level=0)
        patches.enter_context(patch.object(updater, 'rcquant_min_to_normal_min', side_effect=lambda df, kind: df))
        assert event.wait(10)
        assert bar_min.RcquantMinBarDownloader.rcquant_bar_min(updater, 20261029, bar_min.MinDataType.SEC)


class DownloadLockTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.enterContext(patch.object(bar_min, 'RQ_PATH', self.root))
        self.enterContext(patch.object(bar_min.RQInitializer, 'init', return_value=True))
        self.enterContext(patch.object(bar_min, 'rcquant_instrument_list', return_value=pd.DataFrame({'code':['000001.XSHE'], 'is_active':[True]})))
        self.enterContext(patch.object(bar_min, '_save_bar', return_value=True))
        self.updater = bar_min.RcquantMinBarDownloader(indent=0, vb_level=0)
        self.enterContext(patch.object(self.updater, 'rcquant_min_to_normal_min', side_effect=lambda df, kind: df))
        self.calls = self.root/'calls'
        self.enterContext(patch.object(bar_min, 'rq_get_price',
                                      side_effect=lambda *a, **kw: provider(self.root)))


    def test_two_processes_download_once_and_reuse_after_conversion_failure(self):
        context = multiprocessing.get_context('spawn')
        event = context.Event()
        jobs = [context.Process(target=download, args=(self.root, event)) for _ in range(2)]
        for job in jobs:
            job.start()
        event.set()
        for job in jobs:
            job.join(25)
            if job.is_alive():
                job.kill()
                job.join()
            self.assertEqual(job.exitcode, 0)
        self.assertEqual(self.calls.read_text().splitlines(), ['request'])
        self.assertTrue(bar_min.RcquantMinBarDownloader.rcquant_bar_min(self.updater, 20261029, bar_min.MinDataType.SEC))
        self.assertEqual(len(self.calls.read_text().splitlines()), 1)

    def test_sample_cache_does_not_satisfy_full_download(self):
        method = bar_min.RcquantMinBarDownloader.rcquant_bar_min
        self.assertTrue(method(self.updater, 20261029, bar_min.MinDataType.SEC, 1))
        self.assertFalse((self.root/'secmin/20261029.feather').exists())
        self.assertTrue((self.root/'.samples/1/secmin/20261029.feather').exists())
        self.assertTrue(method(self.updater, 20261029, bar_min.MinDataType.SEC))
        self.assertEqual(len(self.calls.read_text().splitlines()), 2)
        self.assertEqual(sample_size.get(), -1)

    def test_failed_provider_can_retry(self):
        with patch.object(bar_min, 'rq_get_price', side_effect=RuntimeError('network')):
            with self.assertRaisesRegex(RuntimeError, 'network'):
                bar_min.RcquantMinBarDownloader.rcquant_bar_min(self.updater, 20261029, bar_min.MinDataType.SEC)
        self.assertTrue(bar_min.RcquantMinBarDownloader.rcquant_bar_min(self.updater, 20261029, bar_min.MinDataType.SEC))

    def test_conversion_failure_reuses_raw_cache(self):
        method = bar_min.RcquantMinBarDownloader.rcquant_bar_min
        with (patch.object(self.updater, 'rcquant_min_to_normal_min', side_effect=ValueError('conversion')),
              self.assertRaisesRegex(ValueError, 'conversion')):
            method(self.updater, 20261029, bar_min.MinDataType.SEC)
        self.assertTrue(method(self.updater, 20261029, bar_min.MinDataType.SEC))
        self.assertEqual(len(self.calls.read_text().splitlines()), 1)

    def test_atomic_failure_preserves_previous_file(self):
        path = self.root/'data.feather'
        path.write_bytes(b'previous')
        def fail(frame, temp, **kwargs):
            temp.write_bytes(b'incomplete')
            raise OSError('disk full')
        with patch('src.proj.Save.df', side_effect=fail), self.assertRaises(OSError):
            atomic_frame(pd.DataFrame({'a':[1]}), path)
        self.assertEqual(path.read_bytes(), b'previous')
        self.assertEqual(list(self.root.iterdir()), [path])

    def test_atomic_save_logs_only_the_published_path(self):
        path = self.root / 'data.feather'
        frame = pd.DataFrame({'a': [1]})
        output = io.StringIO()
        with redirect_stdout(output):
            atomic_frame(frame, path, prefix='RcQuant', vb_level='always')
            atomic_frame(frame, path, prefix='RcQuant', vb_level='always')
            with patch('src.data.download.other_source.rcquant.storage.os.fsync',
                       side_effect=OSError('sync failed')), self.assertRaises(OSError):
                atomic_frame(frame, path, prefix='RcQuant', vb_level='always')
        log = output.getvalue()
        self.assertEqual(log.count(f'RcQuant File Created: {path}'), 1)
        self.assertEqual(log.count(f'RcQuant Overwritten : {path}'), 1)
        self.assertNotIn('.tmp', log)
        pd.testing.assert_frame_equal(pd.read_feather(path), frame)

    def test_compressed_publication_preserves_index_keys_and_nan(self):
        path = self.root / 'data.feather'
        frame = pd.DataFrame({'score': [float('nan'), 1.5]}, index=pd.Index([20, 10], name='secid'))
        for compression in (BAR_IPC, RAW_IPC):
            with self.subTest(compression=compression):
                atomic_frame(frame, path, ipc_compression=compression)
                require_flat_ipc(path)
                stored = pl.read_ipc(path, memory_map=False)
                self.assertEqual(stored.columns, ['secid', 'score'])
                self.assertEqual(stored['secid'].to_list(), [20, 10])
                self.assertEqual(stored['score'].null_count(), 0)
                self.assertEqual(stored['score'].is_nan().to_list(), [True, False])
                before = path.read_bytes()
                with self.assertRaisesRegex(ValueError, 'Unnamed index'):
                    atomic_frame(frame.rename_axis(None), path, ipc_compression=compression)
                self.assertEqual(path.read_bytes(), before)
        frame.to_feather(path)
        with self.assertRaisesRegex(ValueError, 'legacy index layout'):
            require_flat_ipc(path)
