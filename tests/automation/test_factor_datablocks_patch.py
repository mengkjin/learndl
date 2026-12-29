"""Exercise factor loading and repair of legacy stored columns."""
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from src.res.factor.loader.blocks import FactorLoader
from src.data.util import DataBlock
from src.proj import CALENDAR, DB, Dates, PATH
from src.res.factor.calculator import FactorCalculator
from src.res.factor.calculator.snapshot_repair import repair_level_zero


class FactorDataBlocksPatchTest(TestCase):
    key = 'momentum'
    factor = 'umr_new_1m'
    source_dates = [20260413, 20260414, 20260416]

    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(PATH, 'export', root / 'Export'))
        self.enterContext(patch.object(PATH, 'factor', PATH.export / PATH.factor.name))
        PATH.factor.mkdir(parents=True)
        self.enterContext(patch.object(PATH, 'datablock', root / 'DataBlock'))
        self.enterContext(patch.object(CALENDAR, 'updated', return_value=20260415))
        self.enterContext(patch.object(CALENDAR, 'update_to', return_value=20260415))
        self.enterContext(patch.object(DB, 'dates', side_effect=self.stored_dates))
        self.enterContext(patch.object(DB, 'loads', side_effect=self.load_factors))
        self.enterContext(patch.object(DataBlock, 'mask_values', lambda block, **_: block))

    def stored_dates(self, src, key):
        return Dates(self.source_dates if key == self.factor else [])

    def load_factors(self, src, key, dates, **kwargs):
        if key != self.factor:
            return pd.DataFrame()
        return pd.DataFrame(
            [(secid, date, float(secid)) for date in self.source_dates if date in dates
             for secid in (1, 2, 3)], columns=['secid', 'date', key])

    def test_named_loader_keeps_factor_filters_separate_from_logging(self):
        loader = FactorLoader([self.factor], category1=self.key, notice_empty=False, indent=2, vb_level=4)
        block = loader.load(20260413, 20260414)
        self.assertEqual(list(block.feature), [self.factor])
        self.assertEqual(block.last_meaningful_date, 20260414)


class StoredStockFactorPatchTest(TestCase):
    dates = [20260619, 20260622]

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(PATH, 'export', self.root / 'Export'))
        self.enterContext(patch.object(PATH, 'factor', PATH.export / PATH.factor.name))
        PATH.factor.mkdir(parents=True)
        self.enterContext(patch.object(PATH, 'datablock', self.root / 'DataBlock'))
        self.calc = FactorCalculator.get('turn_1m')

    def write_source(self, calc, date, values, **metadata):
        path = calc.target_path(date)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({'secid': [1, 2, 3], calc.factor_name: values, **metadata}).to_feather(path)

    def test_normalized_load_rejects_unknown_columns_and_text_signals(self):
        date = self.dates[-1]
        self.write_source(self.calc, date, [1., 2., 3.], level_0=['a', 'b', 'b'])
        with self.assertRaisesRegex(ValueError, 'turn_1m.*level_0'):
            self.calc.Loads([date], normalize=True)
        for text in ('2.0', 'unparsed'):
            self.write_source(self.calc, date, ['1', text, None])
            with self.assertRaisesRegex(TypeError, 'turn_1m.*numeric'):
                self.calc.Loads([date], normalize=True)
            self.assertEqual(self.calc.Loads([date], normalize=False)['turn_1m'].iloc[1], text)
        self.write_source(self.calc, date, [1., 2., 3.], turn_1m__source_key='archive')
        self.assertNotIn('turn_1m__source_key', self.calc.Loads([date], normalize=True))

    def test_legacy_snapshot_rejects_non_string_column_without_writing(self):
        date = self.dates[-1]
        name = self.calc.factor_name
        self.write_source(self.calc, date, [1., 2., 3.], level_0=['field'] * 3)
        path = self.calc.target_path(date)
        original = path.read_bytes()
        frame = pd.read_feather(path)
        frame[7] = 0
        # PyArrow stringifies mixed column labels when writing Feather.
        with patch.object(pd, 'read_feather', return_value=frame):
            with self.assertRaisesRegex(ValueError, 'unexpected stored factor columns.*7'):
                repair_level_zero(path, name)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(list(path.parent.glob('*.level_0.bak')), [])

    def test_only_normalization_repairs_a_legacy_factor_and_preserves_daily_files(self):
        calc = FactorCalculator.get('turn_3m')
        clean, legacy = self.dates
        self.write_source(calc, clean, [4., 2., 6.])
        self.write_source(calc, legacy, [3., None, 1.], turn_3m__source_key='archive')
        expected = calc.Loads(self.dates, normalize=True)
        path = calc.target_path(legacy)
        clean_inode = calc.target_path(clean).stat().st_ino
        original = pd.read_feather(path)
        labels = pd.Series(['some_field', None, 'some_field'], index=original.index)
        original.assign(level_0=labels).to_feather(path)
        damaged = path.read_bytes()
        self.assertIn('level_0', calc.Load(legacy))
        self.assertIn('level_0', calc.Loads(self.dates))
        self.assertEqual(path.read_bytes(), damaged)
        pd.testing.assert_frame_equal(calc.Loads(self.dates, normalize=True), expected)
        pd.testing.assert_frame_equal(pd.read_feather(path), original, check_exact=True)
        self.assertEqual(calc.target_path(clean).stat().st_ino, clean_inode)
        inode = path.stat().st_ino
        calc.Loads(self.dates, normalize=True)
        self.assertEqual(path.stat().st_ino, inode)
        backup, = path.parent.glob('*.level_0.bak')
        self.assertEqual(backup.read_bytes(), damaged)
