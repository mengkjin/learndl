"""Verify the isolated 600816 replay and sparse DataBlock publication."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
import pandas as pd
import torch

from src.automation.maintenance_jobs import financial_600816 as job
from src.automation.nightly_factor_repair import Repair
from src.data.preprocess import nightly_rebuild as rebuild
from src.data.util import DataBlock
from src.proj import Save
from src.proj.db.io.mmap import ArrayMemoryMap
from src.proj.db.io.dataframe import load_df

__all__ = ['Financial600816MaintenanceTest']


class Financial600816MaintenanceTest(unittest.TestCase):
    def test_value_patch_and_resume_preserve_the_rest_of_the_cross_section(self):
        with TemporaryDirectory() as folder, closing(sqlite3.connect(':memory:')) as db:
            first, second = 20200601, 20200602
            factor = Mock(factor_name='cfev')
            target_path = Path(folder) / 'original'
            target_path.touch()
            factor.target_path.return_value = target_path
            original = pd.DataFrame({'secid': [600816, 123], 'cfev': [np.nan, 9.]})
            corrected = pd.DataFrame({'secid': [600816, 123], 'cfev': [2., 10.]})
            factor.load_factor.return_value = original
            factor.validate_value.side_effect = lambda frame, *_, **__: frame
            factor.side_effect = [corrected, RuntimeError('interrupted'), corrected]
            ledger = Repair(db, Mock(), 0, revision=job._REVISION)
            targets = {'cfev': [first, second]}
            with patch.object(ledger, 'publish') as publish:
                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    job._values(ledger, Mock(), targets, {'cfev': factor})
                self.assertTrue(job._values(ledger, Mock(), targets, {'cfev': factor}))
            self.assertEqual(factor.call_args_list, [call(first), call(second), call(second)])
            self.assertEqual(publish.call_count, 2)
            for entry in publish.call_args_list:
                self.assertEqual(entry.args[0]['cfev'].tolist(), [2., 9.])
            self.assertTrue(pd.isna(original.iloc[0]['cfev']))

    def test_read_repaired_partition_with_legacy_indexed_partition(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            original = pd.DataFrame({'secid': [600816], 'cfev': [1.]})
            repair = pd.DataFrame({'secid': [600816], 'cfev': [2.]})
            original.set_index('secid').to_feather(root / 'old.feather')
            repair.to_feather(root / 'new.feather')
            loaded = load_df({20200601: root / 'old.feather', 20200602: root / 'new.feather'})
            self.assertEqual(loaded['secid'].tolist(), [600816, 600816])
            self.assertEqual(loaded['cfev'].tolist(), [1., 2.])

    def test_sparse_block_keeps_the_gap_and_unrelated_dates(self):
        with TemporaryDirectory() as folder, closing(sqlite3.connect(':memory:')) as db:
            path = Path(folder) / 'X_value.mmap'
            days = [20251103, 20251104, 20251105, 20251106, 20251107]
            secid, feature = np.array([600816]), np.array(['cfev'])
            Save.mmap(torch.tensor([1., 2., 3., 4., 5.]).reshape(1, 5, 1, 1), path,
                      index={'date': np.array(days), 'secid': secid, 'feature': feature})

            def process(first, last):
                self.assertEqual(first, last)
                return DataBlock(torch.tensor([20.]).reshape(1, 1, 1, 1), secid, np.array([first]), feature)

            processor = SimpleNamespace(load_start=days[0], load_end=days[-1], pre_process=Mock(side_effect=process))
            ledger = Repair(db, Mock(), 0, revision='sparse')
            stale = path.parent / '.sparse.value' / '202511-20251104-20251104.mmap'
            Save.mmap(torch.tensor([99.]).reshape(1, 1, 1, 1), stale,
                      index={'date': np.array([days[1]]), 'secid': secid, 'feature': feature})
            ledger.mark('sparse_block', f'fit/value/{stale.stem}')
            path.rename(path.with_name(f'{path.name}.old'))
            with (patch.object(rebuild.PrePros, 'get_processor', return_value=processor),
                  patch.object(DataBlock, 'path_preprocess', return_value=path),
                  patch.object(rebuild, 'Dates', return_value=days[1:4])):
                self.assertTrue(rebuild.rebuild_block(ledger, 'sparse', 'fit', 'value',
                                                      repair_dates={20251031, days[1], days[3]},
                                                      source_stamps={'financial_replay': 1}))
            self.assertEqual(processor.pre_process.call_args_list, [call(days[1], days[1]), call(days[3], days[3])])
            result = ArrayMemoryMap.load(path, index=True)
            self.assertEqual(result['index']['date'].tolist(), days)
            self.assertEqual(result['values'].flatten().tolist(), [1., 20., 3., 20., 5.])
