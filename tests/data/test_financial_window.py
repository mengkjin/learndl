"""Exercise cross-run download receipts, late filings, and the scoped serial PIT reader."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from src.api.pkgs.data import _financial_review
from src.data.download.tushare import downloader
from src.data.download.tushare.basic import financial, financial_history, financial_versions, financial_window as window
from src.data.download.tushare.task.t02_fina import IncomeStatement
from src.data.loader import financial_pit as pit
from src.proj import Base, DB, Dates
from src.proj.db.io.vendor_versions import AVAILABLE_FROM
from tests.data.test_financial_versions import _filing

__all__ = []


class FinancialWindowTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(DB.DBPath, 'Parent', side_effect=lambda source, table: self.root / table))
        self.enterContext(patch.object(window, '_receipt', side_effect=lambda t, p: self.root / f'{t}-{p}.json'))
        self.period = 20200630
        self.cutoff = 20230630
        self.path = DB.DBPath('financial', 'income').path_exact(self.period)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = _filing().assign(secid=976)
        self.rows.to_feather(self.path)

    def test_daily_review_runs_once_right_after_the_last_financial_fetcher(self):
        events = []

        def fetcher(source):
            def fetch(**kwargs):
                events.append((source, window.in_daily_window()))
                return Base.UpdateFlag.SKIPPED

            return Mock(DB_SRC=source, update=fetch)

        updates = downloader.TushareDataDownloader
        items = [fetcher(s) for s in ('financial', 'trade', 'financial', 'information')]
        with (patch.object(updates, 'iter_fetchers', return_value=iter(items)),
              patch.object(downloader, 'TSBackUpDataTransform'),
              patch.object(financial_history, '_attach_revisions') as attachment,
              patch.object(financial_history, '_attach_pit', side_effect=lambda *args: events.append('PIT')) as scan):
            with _financial_review(self.cutoff):
                updates.proceed_update(Base.UpdateType.UPDATE)
            attachment.assert_called_once()
            scan.assert_called_once()
        self.assertEqual(events, [('financial', True), ('trade', True), ('financial', True), 'PIT', ('information', False)])

    def test_verified_unchanged_slices_reused_per_period_without_touching_file(self):
        before = self.path.stat()
        fetcher = IncomeStatement()
        periods = Dates([self.period, 20200930])
        with (window.daily_windows(self.cutoff), patch.object(financial, 'record_snapshot', return_value=None),
              patch.object(DB, 'load', return_value=pd.DataFrame()), patch.object(DB, 'save') as save):
            self.assertTrue(financial.publish_period('income', self.period, self.rows, expected=before))
            save.assert_not_called()
            self.assertEqual(self.path.stat().st_mtime_ns, before.st_mtime_ns)
            self.assertIs(window.current_snapshot('income', self.period), self.rows)
        self.assertIsNone(window.current_snapshot('income', self.period))
        with window.daily_windows(self.cutoff), patch.object(fetcher, '_fina_fetcher_update_dates', return_value=periods):
            self.assertEqual(list(fetcher.target_dates()), [20200930])
            self.assertIsNone(window.current_snapshot('income', self.period))
        with window.daily_windows(self.cutoff + 1):
            self.assertFalse(window.reuse_window('income', self.period))
        with window.daily_windows(self.cutoff):
            self.rows.assign(revenue=2.).to_feather(self.path)
            self.assertFalse(window.reuse_window('income', self.period))
            window._receipt('income', self.period).write_bytes(b'bad')
            self.assertFalse(window.reuse_window('income', self.period))

    def test_only_future_auxiliary_absence_can_be_reused(self):
        with window.daily_windows(self.cutoff):
            for table, period, allowed in [('forecast', 20230930, True), ('express', 20230331, False),
                                           ('income', 20230930, False)]:
                path = DB.DBPath('financial', table).path_exact(period)
                window.record_download(table, period, path, pd.DataFrame())
                self.assertEqual(window.reuse_window(table, period), allowed)
            path = DB.DBPath('financial', 'forecast').path_exact(20230930)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            self.assertFalse(window.reuse_window('forecast', 20230930))

    def test_late_type_five_remains_eligible_on_morning_retry(self):
        with window.daily_windows(self.cutoff):
            window.record_download('income', self.period, self.path, self.rows)
            with patch.object(financial_versions, 'fetch_snapshot', side_effect=AssertionError):
                self.assertFalse(financial_versions._refresh('income', self.period, _filing(), Mock()))
        with (window.daily_windows(self.cutoff),
              patch.object(financial_versions, 'fetch_snapshot', return_value=self.rows) as refresh):
            self.assertTrue(window.reuse_window('income', self.period))
            self.assertFalse(financial_versions._refresh('income', self.period, _filing(), Mock()))
            refresh.assert_called_once()

    def test_scoped_polars_preserves_all_versions_and_outer_reader(self):
        rows = pd.concat([self.rows, self.rows.assign(secid=2), self.rows.assign(secid=3), self.rows],
                         ignore_index=True)
        rows[AVAILABLE_FROM] = pd.array([None, 20230630, None, 20230701], dtype='Int64')
        rows.to_feather(self.path)
        scope = frozenset((976, 2))
        expected = rows.iloc[[0, 1, 3]].reset_index(drop=True)
        with pit.financial_pit_cache():
            full = pit._raw('income', self.period)
            with pit.financial_pit_cache(issuers=scope), patch.object(pit, '_read', side_effect=AssertionError):
                pd.testing.assert_frame_equal(pit._raw('income', self.period), expected)
            self.assertIs(pit._raw('income', self.period), full)
            self.assertEqual(len(full), 4)
        with patch.object(DB, 'load_pl', side_effect=ValueError):
            pd.testing.assert_frame_equal(pit._read_daily(scope, 'income', self.period), expected)
