"""Exercise the nightly alternative backfill with a temporary minute store."""
from __future__ import annotations

from contextlib import closing, redirect_stderr
from datetime import datetime
from io import StringIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import warnings
from zoneinfo import ZoneInfo

import pandas as pd

from src.ops.tasks.script import ScriptRunner
from src.ops import nightly_maintenance
from src.ops.scheduling.nightly_window import load_window
from src.data.download.other_source.rcquant import alt_minute_backfill as alt, bar_min
from src.data.download.other_source.rcquant.initializer import MinDataType, QuotaExceeded


CB, FUT, ETF = MinDataType.CB, MinDataType.FUT, MinDataType.ETF
ROOT = Path(__file__).resolve().parents[2]
DATES = [20100104, 20100105, 20100106]
TZ = ZoneInfo('Asia/Shanghai')


def _bars(code: str, stamp: str) -> pd.DataFrame:
    return pd.DataFrame({
        'order_book_id': [code], 'datetime': [pd.Timestamp(stamp)],
        'open': [10.], 'high': [10.], 'low': [10.], 'close': [10.],
        'volume': [0.], 'total_turnover': [0.],
    }).set_index(['order_book_id', 'datetime'])


class AltBackfillTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.receipt = self.root / '.alt_minute_backfill' / 'cutoffs.json'
        self.enterContext(patch.object(bar_min, 'RQ_PATH', self.root))
        self.enterContext(patch.object(alt, 'MACHINE', SimpleNamespace(updatable=True)))
        self.now = self.enterContext(patch.object(alt.CALENDAR, 'now', return_value=datetime(2026, 12, 4, 21, tzinfo=TZ)))
        self.dates = self.enterContext(patch.object(alt, 'Dates', return_value=DATES))
        self.enterContext(patch.object(bar_min, 'src_start_date', return_value=20230601))
        self.enterContext(patch.object(bar_min, 'stored_dates', side_effect=self._stored_dates))
        self.enterContext(patch.object(alt.DB, 'path', side_effect=self._path))
        self.enterContext(patch(
            'src.proj.db.interface.db_path.DBPath',
            side_effect=lambda source, key: SimpleNamespace(
                path_exact=lambda date: self._path(source, key, date), clear_date_cache=lambda: None,
            ),
        ))
        self.init = self.enterContext(patch.object(bar_min.RQInitializer, 'init', return_value=True))
        self.instruments = self.enterContext(patch.object(bar_min.rqdatac, 'all_instruments', side_effect=self._instruments))
        self.price = self.enterContext(patch.object(bar_min.rqdatac, 'get_price', side_effect=self._price))

    def _path(self, source: str, key: str, date: int, *, use_alt: bool = False) -> Path:
        self.assertFalse(use_alt)
        return self.root / source / key / f'{date}.feather'

    def _stored_dates(self, asset: MinDataType) -> list[int]:
        return [int(p.stem) for p in (self.root / 'trade' / f'{asset}_min').glob('*.feather')]

    def _instruments(self, *, type: str, date: str) -> pd.DataFrame:
        return pd.DataFrame({'order_book_id': [type], 'status': ['Delisted']})

    def _price(self, codes, *, start_date: str, **kwargs) -> pd.DataFrame:
        self.assertEqual(kwargs, {'end_date': start_date, 'frequency': '1m', 'expect_df': True})
        return _bars(codes[0], f'{start_date} 09:31')

    def _requests(self) -> list[tuple[int, str]]:
        return [(int(call.kwargs['start_date']), call.args[0][0]) for call in self.price.call_args_list]

    def _run(self) -> tuple[str, str]:
        return alt.backfill_alt_minutes(lambda: None, 0)

    def test_orders_by_date_and_skips_a_saved_pair_and_persisted_category_cutoff(self):
        existing = self._path('trade', 'fut_min', DATES[-1])
        existing.parent.mkdir(parents=True)
        existing.write_bytes(b'existing')
        original = self._price
        output = StringIO()

        def fetch(codes, *, start_date: str, **kwargs):
            self.assertRegex(output.getvalue(), r"\d{2}:\d{2}:\d{2}\|INFO[^\n]*2 trading days \| fut")
            if codes[0] == CB.instrument and int(start_date) == DATES[1]:
                return None
            return original(codes, start_date=start_date, **kwargs)

        self.price.side_effect = fetch
        with redirect_stderr(output):
            status, details = self._run()
        self.assertEqual(status, 'complete')
        self.assertIn('cb=1, fut=2, etf=3', details)
        self.dates.assert_called_once_with(20100101, 20230531)
        self.assertEqual(existing.read_bytes(), b'existing')
        self.assertEqual(self._requests(), [
            (DATES[-1], CB.instrument), (DATES[-1], ETF.instrument),
            (DATES[1], CB.instrument), (DATES[1], FUT.instrument), (DATES[1], ETF.instrument),
            (DATES[0], FUT.instrument), (DATES[0], ETF.instrument),
        ])
        self.assertEqual(json.loads(self.receipt.read_text())['cb']['date'], DATES[1])
        self.price.reset_mock()
        self._run()
        self.price.assert_not_called()

    def test_frozen_plan_with_real_dates_resumes_after_quota(self):
        from src.proj import Dates

        self.dates.return_value = Dates(DATES)
        kwargs = dict(quota_day='20261204', revision='history_v1')
        self.price.side_effect = QuotaExceeded('fixture quota')
        self.assertEqual(alt.backfill_alt_minutes(lambda: None, 0, **kwargs)[0], alt.ALT_QUOTA_REACHED)
        with closing(sqlite3.connect(self.root / '.sec_none_migration/progress.sqlite')) as db:
            job = alt.Migration(self.root, self.root, db, started_at=None)
            self.assertEqual(job.read('alt_minute_history_v1', 'plan'),
                             [[day, asset.value] for day in reversed(DATES) for asset in (CB, FUT, ETF)])
        self.price.side_effect = self._price
        kwargs['quota_day'] = '20261205'
        self.assertEqual(alt.backfill_alt_minutes(lambda: None, 0, **kwargs)[0], 'complete')
        self.dates.assert_called_once()
        self.assertTrue(self._path('trade', 'cb_min', DATES[0]).is_file())

    def test_finding_last_history_cutoff_queues_one_nightly_completion(self):
        from src.ops import maintenance_nights as nights, maintenance_work as work

        job = work.Job('rcquant_alt_minutes', 'history_v1', '')
        channel = 'nightly_maintenance'
        slot = self.now.return_value.timestamp()
        self.dates.return_value = DATES[-1:]
        self.instruments.side_effect = lambda **_: pd.DataFrame()

        def execute(_job):
            return alt.backfill_alt_minutes(lambda: None, 0, quota_day='20261204', revision=job.revision)

        with (patch.object(alt, '_ASSETS', (CB,)),
              patch.object(alt.CALENDAR, 'cd', return_value=20230531),
              patch.object(work, 'runtime_dir', return_value=self.root),
              patch('src.ops.scheduling.data_maintenance.runtime_dir', return_value=self.root)):
            for run in ('initial', 'retry'):
                nights.begin(slot, slot + 10800, [job], run)
                work.run_work(channel, [job], execute, lambda: None, night=slot)
            with closing(work._db()) as db:
                notices = db.execute('SELECT status,detail,smtp FROM notices WHERE channel=? AND status=?',
                                     (channel, '2026-12-04 complete')).fetchall()
            self.assertTrue(execute(job)[1].startswith('no work'))
        self.assertEqual(json.loads(self.receipt.read_text())['cb']['date'], DATES[-1])
        self.assertEqual([row[0] for row in notices], ['2026-12-04 complete'])
        self.assertIn('no listed instruments', notices[0][1])
        self.assertEqual(notices[0][2], 0)
        self.instruments.assert_called_once()
        self.price.assert_not_called()

    def test_quota_resumes_same_date_and_futures_night_session_keeps_timestamp(self):
        def fetch(codes, *, start_date: str, **kwargs):
            if codes[0] == FUT.instrument:
                raise QuotaExceeded('quota exceeded')
            return self._price(codes, start_date=start_date, **kwargs)

        self.price.side_effect = fetch
        self.assertEqual(self._run()[0], alt.ALT_QUOTA_REACHED)
        self.assertEqual(self._requests(), [(DATES[-1], CB.instrument), (DATES[-1], FUT.instrument)])
        self.assertFalse(self.receipt.exists())
        self.price.reset_mock()
        self.init.reset_mock()

        def resume(codes, *, start_date: str, **kwargs):
            if codes[0] == FUT.instrument and int(start_date) == DATES[-1]:
                self.init.assert_called()
                return _bars(codes[0], '2010-01-05 21:01').assign(trading_date=pd.Timestamp('2010-01-06'))
            return self._price(codes, start_date=start_date, **kwargs)

        self.price.side_effect = resume
        self.assertEqual(self._run()[0], 'complete')
        self.assertEqual(self._requests()[0], (DATES[-1], FUT.instrument))
        frame = pd.read_feather(self._path('trade', 'fut_min', DATES[-1]))
        self.assertEqual(frame['datetime'].iloc[0], pd.Timestamp('2010-01-05 21:01'))

    def test_futures_validate_each_timestamp_and_retry_without_publishing_bad_rows(self):
        monday = 20250421
        good = pd.concat([_bars(FUT.instrument, stamp) for stamp in (
            '2025-04-18 21:01', '2025-04-19 02:30', '2025-04-21 09:31')])
        self.price.side_effect = None
        for wrong in ('2032-06-17 10:15', '2025-04-18 10:15', '2025-04-20 21:01',
                      '2025-04-21 01:30', '2025-04-21 21:01'):
            for labelled in (False, True):
                bad = pd.concat([good, _bars(FUT.instrument, wrong)])
                self.price.return_value = bad.assign(trading_date=monday) if labelled else bad
                with self.subTest(stamp=wrong, labelled=labelled), self.assertRaisesRegex(ValueError, 'session'):
                    alt._backfill_day(monday, FUT, lambda: None, 0)
                self.assertFalse(bar_min.raw_min_path(monday, FUT).exists())
                self.assertFalse(self._path('trade', 'fut_min', monday).exists())
        self.price.return_value = good.assign(trading_date=20250418)
        with self.assertRaisesRegex(ValueError, 'session'):
            alt._backfill_day(monday, FUT, lambda: None, 0)
        stale = bar_min.provider_min_frame(_bars(FUT.instrument, '2032-06-17 10:15'), FUT)
        bar_min.write_min(stale, monday, FUT)
        self.price.return_value = good
        self.assertEqual(alt._backfill_day(monday, FUT, lambda: None, 0), (True, None))
        saved = pd.read_feather(self._path('trade', 'fut_min', monday))
        self.assertEqual(saved['datetime'].tolist(), good.index.get_level_values('datetime').tolist())

    def test_futures_do_not_infer_a_night_session_across_a_holiday(self):
        self.price.side_effect = None
        self.price.return_value = _bars(FUT.instrument, '2025-09-30 21:01')
        with self.assertRaisesRegex(ValueError, 'session'):
            alt._backfill_day(20251009, FUT, lambda: None, 0)
        self.assertFalse(self._path('trade', 'fut_min', 20251009).exists())

    def test_publish_failure_reuses_raw_cache_next_run(self):
        self.dates.return_value = DATES[-1:]
        with patch.object(bar_min, '_save_bar', side_effect=OSError('failed to write database')):
            with self.assertRaisesRegex(RuntimeError, 'failed to write database'):
                self._run()
        self.assertFalse(self.receipt.exists())
        self.price.reset_mock()
        self._run()
        self.assertEqual(self._requests(), [(DATES[-1], FUT.instrument), (DATES[-1], ETF.instrument)])

    def test_confirmed_empty_and_malformed_responses_are_distinct(self):
        self.price.side_effect = None
        for response in ('unavailable', _bars(CB.instrument, '2010-01-06 09:31').drop(columns='close')):
            with self.subTest(response=type(response)):
                self.price.return_value = response
                with self.assertRaises(RuntimeError):
                    self._run()
                self.assertFalse(self.receipt.exists())
        self.price.return_value = _bars(CB.instrument, '2010-01-06 09:31').assign(close=float('nan'))
        self.dates.return_value = DATES[-1:]
        self.instruments.side_effect = lambda *, type, date: (
            self._instruments(type=type, date=date) if type == CB.instrument else pd.DataFrame()
        )
        self.assertEqual(self._run()[0], 'complete')
        cutoffs = json.loads(self.receipt.read_text())
        self.assertEqual(cutoffs['cb']['reason'], 'no finite positive minute closes')
        self.assertEqual(cutoffs['fut']['reason'], 'no listed instruments')
        self.assertFalse(self._path('trade', 'cb_min', DATES[-1]).exists())

    def test_deadline_stops_before_another_category_and_keeps_progress(self):
        published = self._path('trade', 'cb_min', DATES[-1])

        def guard():
            if published.is_file():
                raise alt.EveningEnded

        status, details = alt.backfill_alt_minutes(guard, 0)
        self.assertEqual(status, 'deadline deferred')
        self.assertIn('cb=1, fut=0, etf=0', details)
        self.assertEqual(self._requests(), [(DATES[-1], CB.instrument)])
        self.assertFalse(self.receipt.exists())

    def test_nightly_handoff_before_window_and_on_quota_from_each_provider_step(self):
        stock = Mock(return_value=('complete', 'stock maintenance done'))
        factor = Mock(return_value=('complete', 'factor maintenance done'))
        self.dates.return_value = DATES[-1:]
        epoch = datetime(2026, 12, 4, 21, tzinfo=TZ).timestamp()
        handlers = nightly_maintenance.HANDLERS | {'minute_downstream': stock, 'factor_formula_repair': factor}
        with (
            patch.object(nightly_maintenance, 'MACHINE', SimpleNamespace(name='mengkjin-server')),
            patch.object(nightly_maintenance, 'HANDLERS', handlers),
            patch.object(nightly_maintenance, '_disk_reserve_gib', return_value=0),
            patch.object(nightly_maintenance.time, 'time', return_value=epoch),
        ):
            self.now.return_value = datetime(2026, 12, 4, 20, 59, tzinfo=TZ)
            nightly_maintenance.run()
            self.init.assert_not_called()
            self.instruments.assert_not_called()
            self.price.assert_not_called()
            self.assertEqual(list(self.root.iterdir()), [])
            stock.assert_called_once()
            factor.assert_called_once()

            self.now.return_value = datetime(2026, 12, 4, 21, tzinfo=TZ)
            stock.return_value = ('complete', 'stock downstream resumed locally')
            for offset, provider in enumerate((self.init, self.instruments, self.price)):
                with self.subTest(provider=provider):
                    stock.reset_mock()
                    factor.reset_mock()
                    original = provider.side_effect

                    def quota(*args, **kwargs):
                        warnings.warn('quota exceeded', stacklevel=1)

                    provider.side_effect = quota
                    try:
                        with patch.dict('os.environ', {'LEARNDL_NIGHTLY_SLOT': str(epoch + offset * 86400)}):
                            nightly_maintenance.run()
                            quota_calls = provider.call_count
                            nightly_maintenance.run()
                            self.assertEqual(provider.call_count, quota_calls)
                    finally:
                        provider.side_effect = original
                    self.assertEqual(stock.call_count, 2)
                    self.assertEqual(factor.call_count, 2)
                    self.assertFalse(self.receipt.exists())

    def test_standalone_on_ineligible_machine_skips_before_opening_quota_ledger(self):
        with (patch.object(alt, 'MACHINE', SimpleNamespace(updatable=False, name='offline')),
              patch.object(alt.sqlite3, 'connect', side_effect=AssertionError('opened a quota ledger')),
              patch.object(nightly_maintenance, '_report_status') as report):
            nightly_maintenance.run_alt_minute_backfill()
        report.assert_called_once_with('rcquant_alt_minutes', 'skipped', 'offline does not update RCQuant minute data')
        self.assertEqual(list(self.root.iterdir()), [])
        self.init.assert_not_called()

    def test_config_and_task_center_entrypoint(self):
        epoch = datetime(2026, 12, 4, 21, tzinfo=TZ).timestamp()
        self.assertEqual(
            load_window(ROOT, epoch).tasks, ('rcquant_alt_minutes', 'minute_downstream', 'factor_formula_repair'),
        )
        entry = ScriptRunner.from_key('1_autorun/7_rcquant_alt_min_backfill.py')
        self.assertEqual(entry.header.description, 'Backfill RCQuant alternative asset minute bars')


if __name__ == '__main__':
    unittest.main()
