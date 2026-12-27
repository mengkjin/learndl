"""Check issuer restatements against the two values backdated by the feed."""
from __future__ import annotations

import unittest
from datetime import date, timedelta
from unittest.mock import patch

import pandas as pd

from src.data.loader import financial_data

__all__ = ['IssuerVersionsTest']


class IssuerVersionsTest(unittest.TestCase):
    def test_fuheng_original_and_restatements(self) -> None:
        # The two values labelled as the first publication belong to the later revisions.
        cases = [
            (20231231, 20240427, 'bps', 4.2284, 4.1245, 3.8765),
            (20231231, 20240427, 'diluted2_eps', .532, .5003, .2523),
            (20231231, 20240427, 'invest_capital', 842614901.91, 831352704.03, 804463333.89),
            (20231231, 20240427, 'tangible_asset', 426375335.99, 413125691.43, 386253676.29),
            (20231231, 20240427, 'roic', 9.8273, 9.4242, 5.7647),
            (20240331, 20240427, 'roic', 2.5217, 2.5378, 2.5773),
            (20240630, 20240829, 'bps', 3.3813, 3.2819, 2.8844),
            (20240630, 20240829, 'invest_capital', 1010128209.13, 996125034.78, 940104199.04),
            (20240630, 20240829, 'tangible_asset', 445804640.06, 429330317.3, 372866115.18),
            (20240630, 20240829, 'roic', 4.4424, 4.2084, 1.0283),
            (20240930, 20241030, 'roic', 6.3452, 6.3854, 6.4835),
        ]
        for period, first, field, original, revised, final in cases:
            with self.subTest(period=period, field=field):
                raw = pd.DataFrame({
                    'secid': [920469, 920469, 920469, 600000],
                    'end_date': period,
                    'ann_date': [first, first, 20261224, first],
                    'update_flag': '1',
                    field: [final, revised, 19., 7.],
                }).set_index('end_date')
                with patch.object(financial_data.INDI, 'gets', return_value=raw):
                    rows = financial_data._prepare_filings(financial_data.INDI, (period,), 'indicator', field)
                previous = None
                for day, value in [(first, original), (20250430, revised), (20260430, final), (20261224, 19.)]:
                    before = int((date.fromisoformat(str(day)) - timedelta(days=1)).strftime('%Y%m%d'))
                    for asof, expected in ((before, previous), (day, value)):
                        selected = financial_data._select_pit_rows(rows, field, asof, 'indicator')[field]
                        self.assertEqual(selected.get((920469, period)), expected)
                        if asof >= first:
                            self.assertEqual(selected[(600000, period)], 7.)
                    previous = value
