"""Check historical and current database source names in the frame loader."""
from __future__ import annotations

import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from src.data.loader.loader import FrameLoader
from src.proj import PATH


class RawCacheMigrationTest(TestCase):
    def test_frame_loader_accepts_legacy_names_before_and_after_rename(self):
        db = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'db'
        with patch.object(PATH, 'db', db):
            old = db / 'DB_trade_ts'
            (old / 'day').mkdir(parents=True)
            FrameLoader('trade', 'day')
            old.rename(db / 'DB_trade')
            folder = db / 'DB_trade/day/2024'
            folder.mkdir()
            pd.DataFrame({'secid': [1], 'close': [2.]}).to_feather(folder / 'day.20240102.feather')
            result = FrameLoader('trade_ts', 'day').load(start=20240102, end=20240102)
            self.assertEqual(result['close'].tolist(), [2.])
