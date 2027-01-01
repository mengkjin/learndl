"""Inclusive SW intervals and protection of the existing snapshot on failed downloads."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from src.data.download.tushare.task.t00_info import SWIndustry
from src.data.util.industry import validate_industry_history
from src.data.util.stock_info import INFO
from src.proj import DB, Logger

__all__ = []


def _history() -> pd.DataFrame:
    return pd.DataFrame({
        'secid': [7, 7, 88],
        'l2_name': ['房地产开发', '小金属', '元件'],
        'in_date': [20060901, 20130701, 20100101],
        'out_date': [20090527, 99991231, 99991231],
        'is_new': ['N', 'Y', 'Y'],
    })


class SWIndustryTest(TestCase):
    def test_inclusive_end_and_gap_do_not_reuse_expired_industry(self):
        history = _history().assign(indus=['estate', 'nonferrous', 'electronic'])
        dates = [20060831, 20060901, 20090527, 20090601, 20130628, 20130701]
        with (patch.object(INFO, 'ensure_initiation'),
              patch.object(INFO, '_indus_data', history, create=True)):
            result = list(INFO.iter_daily_industry(dates))
            self.assertEqual([df.indus.get(7) for _, df in result],
                             [None, 'estate', 'estate', None, None, 'nonferrous'])
            for date, df in result:
                pd.testing.assert_frame_equal(df, INFO.get_indus(date))
            self.assertEqual(INFO.get_indus().indus.to_dict(), {7: 'nonferrous', 88: 'electronic'})

    def test_duplicate_same_class_and_conflicting_overlaps(self):
        h = _history()
        # Two company names can refer to the same membership interval.
        validate_industry_history(pd.concat([h, h.iloc[[1]]], ignore_index=True))
        h.loc[0, 'out_date'] = 20130701
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            validate_industry_history(h)
        labels = h.assign(indus=['estate', 'nonferrous', 'electronic'])
        with patch.object(Logger, 'only_once') as warning:
            self.assertEqual(INFO._industry_as_of(labels, 20130701).indus.to_dict(), {88: 'electronic'})
            warning.assert_called_once()
        self.assertEqual(INFO._industry_as_of(labels, 20130702).indus.get(7), 'nonferrous')

    def test_no_missing_coverage_hidden_by_equal_row_count(self):
        original = _history()
        for idx in (0, 1, 2):
            changed = original.copy()
            changed.loc[idx, 'secid'] = 99
            with self.subTest(idx=idx), self.assertRaisesRegex(ValueError, 'lost'):
                validate_industry_history(changed, previous=original)

    def test_corrections_and_new_memberships_can_close_old_intervals(self):
        old = _history()
        revised = old.copy()
        revised.loc[0, 'in_date'] = 20060831
        revised.loc[1, 'l2_name'] = '元件'
        revised.loc[2, ['out_date', 'is_new']] = [20261230, 'N']
        revised.loc[3] = [88, '小金属', 20261231, 99991231, 'Y']
        validate_industry_history(revised, previous=old)

    def test_reject_missing_unmapped_or_invalid_history(self):
        h = _history()
        for frame in (h.iloc[1:], h.assign(l2_name='unknown'), h.assign(in_date=20260230),
                      h.assign(out_date=99991231), h.assign(secid=-1), h.drop(columns='out_date')):
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                validate_industry_history(frame)

    def test_download_rejects_partial_history_before_save_and_clears_info_on_success(self):
        fetcher = SWIndustry()
        old = _history()
        current = old[old.is_new == 'Y'].copy()
        current['out_date'] = None
        closed = old[old.is_new == 'N']
        with (TemporaryDirectory() as temp, patch.object(SWIndustry, 'api'),
              patch.object(fetcher, 'check_server_down', return_value=False),
              patch.object(fetcher, 'iterate_fetch', side_effect=[
                  current, closed.iloc[:0], current.iloc[:1], closed, current, closed]),
              patch.object(DB, 'path', return_value=Path(temp) / 'industry.feather') as path,
              patch.object(DB, 'load', return_value=old), patch.object(DB, 'save') as save,
              patch.object(INFO, 'clear_all') as clear):
            path.return_value.touch()
            for reason in ('response', 'lost'):
                with self.assertRaisesRegex(ValueError, reason):
                    fetcher.update_dates([20261231])
            save.assert_not_called()
            clear.assert_not_called()
            fetcher.update_dates([20261231])
            save.assert_called_once()
            clear.assert_called_once()
            published = save.call_args.args[0]
            self.assertEqual(published.out_date.tolist(), [99991231, 99991231, 20090527])
