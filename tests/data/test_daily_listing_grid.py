"""Listing refresh and independent stock-factor publication checks."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.data.download.tushare.basic import InfoFetcher
from src.data.download.tushare.task.t00_info import Description
from src.data.loader import DATAVENDOR
from src.data.util.stock_info import INFO
from src.proj import DB, Dates
from src.res.factor.calculator.factor_calc import FactorCalculator, StockFactorCalculator
from src.res.factor.calculator.validation import validate_listed_cross_section

__all__ = []

_DAY = 20250710


def _description() -> pd.DataFrame:
    return pd.DataFrame({
        'secid': [1, 2, 3, 4, 5, 6],
        'list_dt': [20100101, 20250710, 20250711, 20100101, 20100101, 20250710],
        'delist_dt': [99991231, 99991231, 99991231, 20250710, 99991231, 99991231],
        'exchange_name': ['SSE', 'SZSE', 'SZSE', 'SSE', 'OTHER', 'BSE'],
    })


class DailyListingGridTest(TestCase):
    def test_refresh_evicts_same_day_and_undated_caches_even_on_interrupted_update(self):
        for error in (None, OSError('partial write')):
            with (self.subTest(error=error), patch.object(INFO, 'clear_all') as clear,
                  patch.object(INFO, 'get_secid', return_value=np.array([1, 2, 6])),
                  patch.object(INFO, 'get_desc', return_value=_description()),
                  patch.object(DATAVENDOR, 'day_secids', {_DAY: np.array([1, 4])}),
                  patch.dict(vars(DATAVENDOR), all_stocks=pd.DataFrame({'secid': [1, 4]})),
                  patch.object(InfoFetcher, 'update_dates', return_value=Dates(_DAY), side_effect=error)):
                self.assertEqual(DATAVENDOR.secid(_DAY).tolist(), [1, 4])
                if error is None:
                    self.assertEqual(list(Description().update_dates([_DAY])), [_DAY])
                else:
                    with self.assertRaisesRegex(OSError, 'partial write'):
                        Description().update_dates([_DAY])
                clear.assert_called_once()
                self.assertNotIn('all_stocks', vars(DATAVENDOR))
                self.assertEqual(DATAVENDOR.secid(_DAY).tolist(), [1, 2, 6])

    def test_independent_membership_tracks_file_replacement_and_date_boundaries(self):
        with TemporaryDirectory() as root:
            desc = Path(root) / 'description.feather'
            desc.write_bytes(b'first')
            with (patch.object(DB, 'path', return_value=desc),
                  patch.object(DB, 'load', side_effect=lambda *a, **kw: _description()) as read):
                self.assertEqual(INFO.publication_members(_DAY), {1, 2, 6})
                self.assertEqual(INFO.publication_members(_DAY), {1, 2, 6})
                self.assertEqual(read.call_count, 1)
                self.assertEqual(INFO.publication_members(20250709), {1, 4})
                self.assertEqual(INFO.publication_members(20250711), {1, 2, 3, 6})
                replacement = Path(root) / 'replacement'
                replacement.write_bytes(b'other')
                replacement.replace(desc)
                read.side_effect = lambda *a, **kw: _description().replace({'secid': {2: 9}})
                self.assertEqual(INFO.publication_members(_DAY), {1, 9, 6})
                self.assertEqual(read.call_count, 4)

    def test_unknown_listing_dates_do_not_become_calendar_start(self):
        source = _description()
        source.loc[source.secid.eq(1), 'list_dt'] = -1
        source.loc[source.secid.eq(2), 'list_dt'] = 0
        with patch.object(DB, 'load', return_value=source), patch(
                'src.data.util.stock_info._listing_version', return_value=(Path('sentinel'), 0, 1, 0)):
            self.assertEqual(INFO.publication_members(_DAY), {6})

    def test_keys_verified_under_publication_lock_and_on_skipped_writes(self):
        with TemporaryDirectory() as root:
            target = Path(root) / 'fixture.feather'
            target.write_bytes(b'trusted')
            calc = Mock(factor_name='fixture', db_src='stock_factor', db_key='fixture', indent=0, is_market=False)
            calc.validate_value.side_effect = lambda df, *a, **kw: df
            stock = cast(StockFactorCalculator, calc)
            with (patch.object(DB, 'path', return_value=target), patch.object(DB, 'save', return_value=True) as save,
                  patch.object(INFO, 'publication_members', return_value=frozenset({1, 2, 6})),
                  patch.object(DATAVENDOR, 'day_secids', {_DAY: np.array([1, 4, 6])})):
                for keys in ([1, 6], [1, 4, 6], [1, 2, 4, 6], [1, 1, 6], [1, None, 6]):
                    with self.subTest(keys=keys):
                        frame = pd.DataFrame({'secid': keys, 'fixture': 1.0})
                        calc.return_value = calc.load_factor.return_value = frame
                        with self.assertRaises(ValueError):
                            StockFactorCalculator.calc_and_deploy(stock, _DAY, overwrite=True)
                        self.assertFalse(FactorCalculator.verify_publication(stock, _DAY))
                save.assert_not_called()
                self.assertEqual(target.read_bytes(), b'trusted')
                complete = pd.DataFrame({'secid': [6, 2, 1], 'fixture': [1., np.nan, 2.]})
                calc.return_value = calc.load_factor.return_value = complete
                self.assertTrue(StockFactorCalculator.calc_and_deploy(stock, _DAY, overwrite=True))
                self.assertTrue(FactorCalculator.verify_publication(stock, _DAY))
                save.assert_called_once()

    def test_same_length_swap_shows_both_sides(self):
        frame = pd.DataFrame({'secid': [1, 4, 6], 'fixture': 1.0})
        with (patch.object(INFO, 'publication_members', return_value=frozenset({1, 2, 6})),
              self.assertRaisesRegex(ValueError, r'missing=1 \[2\], extra=1 \[4\]')):
            validate_listed_cross_section(frame, 'fixture', _DAY)
