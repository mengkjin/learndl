"""Exercise protected rollback, interrupted output restoration, and verification."""
from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from src.ops.scheduling import channels, priority, rollback_control
from src.ops.scheduling.autofix_store import Store, initialize
from src.ops.rollback.transaction import RollbackStage, execute_rollback

__all__ = []


class RollbackTransactionTest(unittest.TestCase):
    def setUp(self):
        temp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.control = temp / 'control'
        self.root = temp / 'data'
        self.root.mkdir()
        initialize(self.control, temp / 'checkout')
        store = Store(self.control)
        priority.initialize(store)
        channels.initialize(store)
        self.window = rollback_control.RollbackWindow(20261211, 20261214, 20261215, 20261116)
        cfg = {'scheduler_version': 3, 'rollback_admission': 1}
        for name in ('channels', 'config', 'priority'):
            self.enterContext(patch(f'src.ops.scheduling.{name}.installed_config', return_value=cfg))
        self.enterContext(patch('src.ops.scheduling.install_flow.check_business_tasks'))
        self.enterContext(patch('src.ops.scheduling.install_request.reconcile', return_value={}))
        self.enterContext(patch('src.ops.scheduling.install_request.current', return_value={}))
        self.enterContext(patch('src.ops.scheduling.maintenance_gate._script_code_lease', side_effect=nullcontext))
        self.runtime = temp / 'runtime'
        self.enterContext(patch.object(rollback_control, 'state_dir', return_value=self.control))
        self.enterContext(patch('src.ops.scheduling.training_maintenance.runtime_dir', return_value=self.runtime))

    def execute(self, stages, *, verify=None):
        execute_rollback(directory=self.control, root=self.root, window=self.window, stages=stages,
                         verify=verify if verify is not None else Mock())

    def test_resume_restores_partial_step_and_reuses_verified_step(self):
        source = self.root / 'day'
        source.write_text('old')
        derived = self.root / 'derived'
        derived.write_text('prior derived')
        initially_missing = self.root / 'new'
        existing = Mock(side_effect=lambda: source.write_text('corrected'))

        def failure():
            derived.write_text('partial')
            initially_missing.write_text('partial new')
            raise ValueError('interrupted writer')

        def retry():
            self.assertEqual(derived.read_text(), 'prior derived')
            self.assertFalse(initially_missing.exists())
            derived.write_text('clean')
            initially_missing.write_text('new')

        sources = RollbackStage('source', (source,), existing, Mock())
        with self.assertRaisesRegex(ValueError, 'interrupted'):
            self.execute((sources, RollbackStage('derived', (derived, initially_missing), failure, Mock())))
        self.assertTrue(rollback_control.active(self.control))
        self.execute((sources, RollbackStage('derived', (derived, initially_missing), retry, Mock())))
        existing.assert_called_once()
        self.assertEqual((source.read_text(), derived.read_text(), initially_missing.read_text()),
                         ('corrected', 'clean', 'new'))
        self.assertFalse(rollback_control.active(self.control))

    def test_process_exit_mid_stage_recovers_the_original_files_before_retry(self):
        replacing = self.root / 'old'
        created = self.root / 'new'
        replacing.write_text('trusted previous result')
        worker = """from contextlib import nullcontext
import os
from pathlib import Path
import sys
from unittest.mock import patch
from src.ops.scheduling.rollback_control import RollbackWindow
from src.ops.rollback.transaction import RollbackStage, execute_rollback
control, root, runtime = map(Path, sys.argv[1:])
old, new = root / 'old', root / 'new'
def crash():
    old.write_text('partially published')
    new.write_text('partially created')
    os._exit(73)
config = {'scheduler_version': 3, 'rollback_admission': 1}
with (patch('src.ops.scheduling.channels.installed_config', return_value=config),
      patch('src.ops.scheduling.config.installed_config', return_value=config),
      patch('src.ops.scheduling.priority.installed_config', return_value=config),
      patch('src.ops.scheduling.install_request.reconcile', return_value={}),
      patch('src.ops.scheduling.install_flow.check_business_tasks'),
      patch('src.ops.scheduling.training_maintenance.runtime_dir', return_value=runtime),
      patch('src.ops.scheduling.rollback_control.state_dir', return_value=control),
      patch('src.ops.scheduling.maintenance_gate._script_code_lease', side_effect=nullcontext)):
    execute_rollback(directory=control, root=root, window=RollbackWindow(20261211, 20261214, 20261215, 20261116),
                     stages=(RollbackStage('output', (old, new), crash, lambda: None),), verify=lambda: None)
"""
        child = subprocess.run(
            [sys.executable, '-c', worker, str(self.control), str(self.root), str(self.runtime)],
            timeout=30,
        )
        self.assertEqual(child.returncode, 73)
        self.assertTrue(rollback_control.active(self.control))
        self.assertEqual(replacing.read_text(), 'partially published')
        self.assertTrue(created.is_file())

        def retry() -> None:
            self.assertEqual(replacing.read_text(), 'trusted previous result')
            self.assertFalse(created.exists())
            replacing.write_text('verified replacement')
            created.write_text('verified new result')

        self.execute((RollbackStage('output', (replacing, created), retry, Mock()),))
        self.assertFalse(rollback_control.active(self.control))
        self.assertEqual(replacing.read_text(), 'verified replacement')
        self.assertEqual(created.read_text(), 'verified new result')

    def test_final_validation_failure_and_tamper_keep_admission_closed(self):
        file = self.root / 'result'
        writer = Mock(side_effect=lambda: file.write_text('verified'))
        stage = RollbackStage('output', (file,), writer, Mock())
        with self.assertRaisesRegex(ValueError, 'independent comparison'):
            self.execute((stage,), verify=Mock(side_effect=ValueError('independent comparison failed')))
        file.write_text('unapproved')
        with self.assertRaisesRegex(RuntimeError, 'was changed'):
            self.execute((stage,))
        writer.assert_called_once()
        self.assertTrue(rollback_control.active(self.control))

    def test_corrected_quotes_match_clean_adjusted_prices_and_leave_trusted_day_unchanged(self):
        import pandas as pd

        from src.data.util.prices import adjusted
        from src.data.util.prices.listing import update_listing_prices
        from src.proj import CALENDAR, DB, PATH
        from src.proj.db.interface.db_path import DBPath
        from src.ops.rollback.quotes import quote_stage
        from src.ops.rollback.listing import listing_price_stage

        def frame(ids, values):
            return pd.DataFrame({'secid': ids, 'adjfactor': 1.0, 'preclose': values,
                                 **{key: values for key in adjusted.PRICE_COLS}})

        friday = frame([1, 2], [10.0, 40.0])
        monday = frame([1, 3], [12.0, 18.0])
        tuesday = frame([1, 2, 3], [14.0, 42.0, 20.0])
        prior_monday = frame([1, 3], [10.0, 16.0])
        trusted = friday.drop(columns=['adjfactor', 'preclose'])
        description = pd.DataFrame({'secid': [1, 2, 3],
                                    'list_dt': [self.window.trusted, self.window.trusted, self.window.source_start],
                                    'delist_dt': 0})
        clean = {}
        clean_root = self.root.parent / 'reference'
        dates = (20261214, 20261215)
        self.assertEqual(int(CALENDAR.td(self.window.trusted)), self.window.trusted)
        with patch.object(PATH, 'db', clean_root):
            DBPath.instance_cache.clear()
            DB.save(description, 'information', 'description', vb_level='never')
            for date, data in ((self.window.trusted, friday), (dates[0], monday), (dates[1], tuesday)):
                DB.save(data, 'trade', 'day', date)
            DB.save(trusted, 'trade', 'adjprice', self.window.trusted)
            for date in dates:
                clean[date] = adjusted.calc_adjprice(date)
                DB.save(clean[date], 'trade', 'adjprice', date)
            update_listing_prices()
            clean_listing = DB.load('information', 'list_day_price', vb_level='never')
        with patch.object(PATH, 'db', self.root):
            DBPath.instance_cache.clear()
            self.addCleanup(DBPath.instance_cache.clear)
            DB.save(friday, 'trade', 'day', self.window.trusted)
            DB.save(trusted, 'trade', 'adjprice', self.window.trusted)
            DB.save(description, 'information', 'description', vb_level='never')
            for date, quotes in zip(dates, (prior_monday, tuesday), strict=True):
                DB.save(quotes, 'trade', 'day', date)
                DB.save(trusted, 'trade', 'adjprice', date)
            update_listing_prices()
            prior_listing = DB.load('information', 'list_day_price', vb_level='never')
            self.assertEqual(prior_listing.loc[prior_listing.secid == 3, 'adj_list_price'].item(), 16.0)
            files = tuple(DB.path('trade', key, self.window.trusted) for key in ('day', 'adjprice'))
            before = tuple(path.read_bytes() for path in files)
            corrected: dict[int, pd.DataFrame] = dict(zip(dates, (monday, tuesday), strict=True))
            later = int(CALENDAR.td(dates[-1], 1))
            DB.save(trusted, 'trade', 'adjprice', later, vb_level='never')
            with self.assertRaisesRegex(ValueError, 'leave a stale suffix'):
                quote_stage(self.window, corrected)
            DB.path('trade', 'adjprice', later).unlink()
            planned = quote_stage(self.window, corrected)

            def verify():
                for date in dates:
                    published = DB.load('trade', 'adjprice', date).sort_values('secid').reset_index(drop=True)
                    expected = clean[date].sort_values('secid').reset_index(drop=True)
                    pd.testing.assert_frame_equal(published, expected, check_dtype=False)
                self.assertEqual(tuple(path.read_bytes() for path in files), before)
                listing = DB.load('information', 'list_day_price', vb_level='never')
                pd.testing.assert_frame_equal(listing, clean_listing, check_dtype=False)
                pd.testing.assert_frame_equal(listing.loc[listing.secid != 3], prior_listing.loc[prior_listing.secid != 3])

            self.execute((planned, listing_price_stage(self.window)), verify=verify)
            self.assertFalse(rollback_control.active(self.control))

    def test_forward_labels_match_clean_rebuild_and_only_replace_mature_affected_files(self):
        import pandas as pd

        from src.data.loader import DATAVENDOR, RISK, TRADE
        from src.res.derived.labels import ClassicLabelsUpdater
        from src.data.util import INFO
        from src.data.util.prices.adjusted import PRICE_COLS
        from src.proj import CALENDAR, DB, PATH
        from src.proj.db.interface.db_path import DBPath
        from src.ops.rollback.labels import label_stage

        self.enterContext(patch.object(INFO, 'mask_list_dt', side_effect=lambda frame: frame))
        self.addCleanup(DBPath.instance_cache.clear)
        self.addCleanup(TRADE.clear_all)
        self.addCleanup(RISK.clear_all)
        self.window = rollback_control.RollbackWindow(
            self.window.trusted, self.window.source_start, self.window.cutoff,
            int(CALENDAR.td(self.window.source_start, -21)),
        )
        cutoff = self.window.cutoff
        last_future_day = int(CALENDAR.td(cutoff, 1))
        self.enterContext(patch.object(CALENDAR, 'update_to', return_value=last_future_day))
        timeline = [int(date) for date in CALENDAR.range(
            int(CALENDAR.td(self.window.derived_start, -3)), last_future_day, 'td', until_today=False,
        )]
        specs = ClassicLabelsUpdater.label_jobs()
        expected: dict[tuple[str, int], pd.DataFrame] = {}
        untouched: dict[tuple[str, int], bytes] = {}

        for root in (self.root.parent / 'clean-label-reference', self.root):
            with patch.object(PATH, 'db', root):
                DBPath.instance_cache.clear()
                TRADE.clear_all()
                RISK.clear_all()
                DATAVENDOR._list_day_price = None
                DB.save(pd.DataFrame({'secid': [1], 'list_dt': [20150105], 'adj_list_price': [10.0]}),
                        'information', 'list_day_price', vb_level='never')
                for offset, date in enumerate(timeline):
                    base_price = 10.0 + offset / 2
                    correction = 2.0 if root != self.root and date == self.window.source_start else 0.0
                    DB.save(pd.DataFrame({'secid': [1], **{field: [base_price + correction] for field in PRICE_COLS}}),
                            'trade', 'adjprice', date, vb_level='never')
                    DB.save(pd.DataFrame({'secid': [1], 'resid': [offset / 1000]}),
                            'models', 'tushare_cne5_res', date, vb_level='never')
                for days, lag1, price, key in specs:
                    horizon = days + lag1
                    for maturity in (self.window.trusted, self.window.source_start, cutoff, last_future_day):
                        date = int(CALENDAR.td(maturity, -horizon))
                        ClassicLabelsUpdater.update_one(date, days, lag1, key, price_type=price)
                        path = DB.path('labels', key, date)
                        if root != self.root and self.window.source_start <= maturity <= cutoff:
                            expected[key, date] = DB.load('labels', key, date, vb_level='never')
                        elif root == self.root and maturity in (self.window.trusted, last_future_day):
                            untouched[key, date] = path.read_bytes()
                if root != self.root:
                    continue

                stage = label_stage(self.window)
                self.assertEqual(set(stage.outputs), {DB.path('labels', key, date) for key, date in expected})
                changed = [key for key, frame in expected.items()
                           if not frame.equals(DB.load('labels', *key, vb_level='never'))]
                self.assertGreater(len(changed), 0)
                corrected = DB.load('trade', 'adjprice', self.window.source_start)
                corrected.loc[:, list(PRICE_COLS)] += 2.0
                DB.save(corrected, 'trade', 'adjprice', self.window.source_start, vb_level='never')
                with self.assertRaisesRegex(ValueError, 'requires earlier verified outputs'):
                    self.execute((stage,))
                self.assertFalse(rollback_control.active(self.control))
                inputs = RollbackStage('reference-inputs', stage.requires, Mock(), Mock())

                def verify():
                    for (key, date), frame in expected.items():
                        pd.testing.assert_frame_equal(DB.load('labels', key, date), frame)
                    for (key, date), content in untouched.items():
                        self.assertEqual(DB.path('labels', key, date).read_bytes(), content)

                self.execute((inputs, stage), verify=verify)
                self.assertFalse(rollback_control.active(self.control))

    def test_market_factor_rebuild_covers_both_sessions_and_preserves_other_rows(self):
        import pandas as pd

        from src.proj import CALENDAR, DB, PATH
        from src.proj.db.interface.db_path import DBPath
        from src.res.factor.defs.market.level0.market.event import platform_breakout
        from src.ops.rollback.market import market_factor_stage

        days = CALENDAR.range(int(CALENDAR.td(self.window.trusted, -10)),
                              int(CALENDAR.td(self.window.cutoff, 1)), 'td', until_today=False)
        closing = pd.DataFrame({'trade_date': days, 'high': 100.0, 'low': 99.0, 'pct_chg': 0.0})
        closing.loc[closing['trade_date'] == int(CALENDAR.td(self.window.source_start, -6)), 'high'] = 110.0
        self.addCleanup(DBPath.instance_cache.clear)
        calc = platform_breakout()
        with patch.object(PATH, 'db', self.root), patch.object(PATH, 'export', self.root / 'export'):
            DBPath.instance_cache.clear()
            DB.save(closing, 'index_daily', '000985.CSI', vb_level='never')
            latest = int(days[-1])
            self.assertTrue(calc.recalculate(latest))
            before = calc.load_factor()
            self.assertFalse(before.loc[before.date == self.window.source_start, calc.factor_name].item())
            closing.loc[closing['trade_date'] == self.window.source_start, 'pct_chg'] = 2.0
            DB.save(closing, 'index_daily', '000985.CSI', vb_level='never')
            stage = market_factor_stage(self.window, (calc,))
            self.assertIsNotNone(stage)
            assert stage is not None
            clean = calc.calc_history(latest)
            self.assertTrue(clean.loc[clean.date == self.window.source_start, calc.factor_name].item())
            with self.assertRaisesRegex(ValueError, 'review stop'):
                self.execute((stage,), verify=Mock(side_effect=ValueError('review stop')))
            original = DB.path('index_daily', '000985.CSI').read_bytes()
            changed = closing.assign(pct_chg=0.0)
            DB.save(changed, 'index_daily', '000985.CSI', vb_level='never')
            retry = market_factor_stage(self.window, (calc,))
            assert retry is not None
            with self.assertRaisesRegex(RuntimeError, 'inventory changed'):
                self.execute((retry,))
            DB.path('index_daily', '000985.CSI').write_bytes(original)
            self.execute((stage,))
            saved = calc.load_factor()
            within = saved.date.between(self.window.source_start, self.window.cutoff)
            pd.testing.assert_frame_equal(saved.loc[within], clean.loc[within], check_dtype=False)
            pd.testing.assert_frame_equal(saved.loc[~within], before.loc[~within])

    def test_completed_rollback_holds_overlapping_training_checkpoints_before_releasing_queue(self):
        from src.ops.scheduling.training_maintenance import candidates
        from src.ops.scheduling.training_resume import execute
        from src.ops.scheduling.worklist_state import AutomaticDeferred

        folder = self.runtime / 'maintenance-resumes'
        folder.mkdir(parents=True)
        keys = ('past', 'overlap', 'fresh')
        default = {'ready': True, 'managed_parent': None, 'worklist': None, 'schedule_name': 'fixture',
                   'model_path': 'fixture', 'email': False, 'end': self.window.cutoff, 'stage': 1,
                   'weights': {'checkpoint': 'digest'}, 'completed': [[self.window.trusted, 0]]}
        for key, settings in zip(keys, (
                {'end': 20261113}, {}, {'after_stage': 'data', 'allow_empty_fit': True, 'weights': {}, 'completed': []},
        ), strict=True):
            (folder / f'{key}.json').write_text(json.dumps(default | settings | {'id': key}))
        output = self.root / 'corrected'

        def write() -> None:
            output.write_text('ok')

        stage = RollbackStage('output', (output,), write, Mock())
        with self.assertRaisesRegex(ValueError, 'reference failed'):
            self.execute((stage,), verify=Mock(side_effect=ValueError('reference failed')))
        self.assertNotIn('blocked_by_data_rollback', json.loads((folder / 'overlap.json').read_text()))
        request = rollback_control.request(self.control)
        self.assertIsNotNone(request)
        assert request is not None
        self.execute((stage,))
        self.assertFalse(rollback_control.active(self.control))
        self.assertEqual(json.loads((folder / 'overlap.json').read_text())['blocked_by_data_rollback'], request.id)
        store = Mock()
        store.get.return_value = {}
        self.assertEqual({row['id'] for row in candidates(store)}, {'past', 'fresh'})
        with self.assertRaisesRegex(AutomaticDeferred, request.id):
            execute({'id': 'overlap'})

    def test_existing_catalog_cannot_hide_a_skipped_factor_rebuild(self):
        import pandas as pd

        from src.data import DATAVENDOR
        from src.ops.rollback.export import factor_export_stage
        from src.ops.rollback.stock import stock_factor_stage
        from src.proj import Base, PATH
        from src.res.factor.calculator import StockFactorHierarchy, StockFactorUpdater
        from src.res.factor.calculator.update_jobs import UpdateJobDate
        from src.res.factor.defs.stock.level0.behavior.liquidity_cap import lncap

        table = pd.DataFrame({'factor_name': ['lncap']})
        published = self.root / 'factor_list.csv'
        published.write_text(table.to_csv(index=False))
        updater = StockFactorUpdater()
        with (patch.object(PATH, 'export', self.root / 'export'),
              patch.object(updater, 'jobs', [UpdateJobDate(lncap(), self.window.source_start, overwrite=True)]),
              patch.object(updater, 'collect_jobs'),
              patch.object(updater, 'process_collected_jobs', return_value=Base.UpdateFlag.SKIPPED),
              patch.object(DATAVENDOR, 'clear_all'),
              patch.object(StockFactorHierarchy, 'factor_table_paths', return_value=(published,)),
              patch.object(StockFactorHierarchy, 'full_factor_table', return_value=table) as export_table):
            export = factor_export_stage()
            export.verify()
            export_table.reset_mock()
            stock = stock_factor_stage(self.window)
            assert stock is not None
            with self.assertRaisesRegex(RuntimeError, 'did not finish all planned jobs'):
                self.execute((stock, export))
            export_table.assert_not_called()
        self.assertEqual(published.read_text(), table.to_csv(index=False))
        self.assertTrue(rollback_control.active(self.control))

    def test_stock_calculator_rebuild_matches_clean_runs_and_replaces_stale_cached_input(self):
        import numpy as np
        import pandas as pd

        from src.data import DATAVENDOR
        from src.proj import CALENDAR, DB, Dates, PATH
        from src.proj.db.interface.db_path import DBPath
        from src.res.factor.calculator import StockFactorUpdater
        from src.res.factor.defs.stock.level0.behavior.liquidity_cap import lncap
        from src.ops.rollback.stock import stock_factor_stage

        days = [self.window.trusted, self.window.source_start, self.window.cutoff]
        self.assertEqual(int(CALENDAR.td(days[0], 1)), days[1])
        calc = lncap()
        ids = np.arange(1, 121)
        updater = StockFactorUpdater()
        self.enterContext(patch.object(DATAVENDOR, 'secid', return_value=ids))
        self.enterContext(patch.object(updater, 'groups_multiprocessing', False))
        self.enterContext(patch.object(updater, 'jobs_multithreading', False))
        self.enterContext(patch.object(updater, 'calculators', return_value=[calc]))
        self.enterContext(patch.object(calc, 'target_dates', return_value=Dates(days[1:])))
        self.addCleanup(DBPath.instance_cache.clear)
        self.addCleanup(DATAVENDOR.TRADE.clear_all)
        expected: dict[int, pd.DataFrame] = {}

        for root in (self.root.parent / 'clean-stock-reference', self.root):
            with patch.object(PATH, 'db', root), patch.object(PATH, 'export', root / 'export'):
                DATAVENDOR.TRADE.clear_all()
                DBPath.instance_cache.clear()
                for date in days:
                    price = 20.0 if date == days[1] and root != self.root else 10.0
                    DB.save(pd.DataFrame({'secid': ids, 'total_share': ids * 100, 'close': price}),
                            'trade', 'day_val', date, vb_level='never')
                    self.assertTrue(calc.update_day_factor(date, overwrite=True))
                    if root != self.root:
                        expected[date] = calc.load_factor(date)
                if root != self.root:
                    continue
                prior = calc.target_path(days[0]).read_bytes()
                self.assertFalse(calc.load_factor(days[1]).equals(expected[days[1]]))
                inputs = DB.load('trade', 'day_val', days[1]).assign(close=20.0)
                DB.save(inputs, 'trade', 'day_val', days[1], vb_level='never')
                planned = stock_factor_stage(self.window)
                self.assertIsNotNone(planned)
                assert planned is not None
                self.execute((planned,))
                for date in days:
                    pd.testing.assert_frame_equal(calc.load_factor(date), expected[date])
                self.assertEqual(calc.target_path(days[0]).read_bytes(), prior)

    def test_statistics_rebuilds_mature_daily_and_weekly_rows_and_retains_neighbors(self):
        import numpy as np
        import pandas as pd

        from src.data import DATAVENDOR
        from src.proj import CALENDAR, DB, Dates, PATH
        from src.proj.db.interface.db_path import DBPath
        from src.res.factor.calculator import FactorStatsUpdater
        from src.res.factor.core import StockFactor
        from src.res.factor.defs.stock.level0.behavior.liquidity_cap import lncap
        from src.shared.numeric.factor_groups import GROUPING_VERSION
        from src.shared.numeric.return_version import RETURN_VERSION
        from src.ops.rollback.stats import factor_stats_stage

        calc = lncap()
        ids = np.arange(1, 31)
        day_targets = [int(CALENDAR.td(self.window.source_start, -1)), self.window.source_start]
        week_targets = [int(CALENDAR.td(day, -5)) for day in (self.window.source_start, self.window.cutoff)]
        origin = int(CALENDAR.td(week_targets[0], -1))
        beyond_cutoff = self.window.cutoff
        self.enterContext(patch.object(FactorStatsUpdater, 'calculators', return_value=[calc]))
        self.enterContext(patch.object(DATAVENDOR, 'secid', return_value=ids))
        self.addCleanup(DBPath.instance_cache.clear)

        def factors(dates):
            index = pd.MultiIndex.from_product([list(dates), ids], names=['date', 'secid'])
            values = np.tile(ids, len(dates)).astype(float)
            return StockFactor(pd.DataFrame({calc.factor_name: values}, index=index))

        def realized(secids, dates, nday, lag, **kwargs):
            index = pd.MultiIndex.from_product([dates, secids], names=['date', 'secid'])
            returns = np.concatenate([
                ((-1 if int(CALENDAR.td(int(date), nday + lag - 1)) == self.window.source_start else 1)
                 * secids / 1000)
                for date in dates
            ])
            return Mock(to_dataframe=Mock(return_value=pd.DataFrame({'ret': returns}, index=index).reset_index()))

        def industries(secids, dates):
            index = pd.MultiIndex.from_product([dates, secids], names=['date', 'secid'])
            return Mock(to_dataframe=Mock(return_value=pd.DataFrame({'sample_industry': 1.0}, index=index)))

        with (patch.object(PATH, 'export', self.root), patch.object(calc, 'Factor', side_effect=factors),
              patch.object(DATAVENDOR, 'nday_fut_ret', side_effect=realized),
              patch.object(DATAVENDOR, 'risk_industry_exp', side_effect=industries)):
            DBPath.instance_cache.clear()
            seed_dates = sorted({day_targets[0], *week_targets})
            for date in seed_dates:
                frame = factors([date]).frame().reset_index().drop(columns='date')
                DB.save(frame, calc.db_src, calc.db_key, date, vb_level='never')
            old = pd.DataFrame({'date': [origin, beyond_cutoff], 'ic': [8.0, 9.0], 'grouping_version': 'fixture-old',
                                'return_version': RETURN_VERSION})
            for period in ('daily', 'weekly'):
                DB.save(old, f'factor_stats_{period}', calc.db_key, vb_level='never')
            planned = factor_stats_stage(self.window, {calc.factor_name: Dates([day_targets[1]])})
            self.assertIsNotNone(planned)
            assert planned is not None
            self.execute((planned,))
            for period, expected_dates in (('daily', day_targets), ('weekly', week_targets)):
                after = DB.load(f'factor_stats_{period}', calc.db_key)
                actual = after.loc[after.date.isin(expected_dates)].reset_index(drop=True)
                clean: pd.DataFrame = getattr(factors(expected_dates), f'{period}_stats')()
                clean = clean.assign(grouping_version=GROUPING_VERSION, return_version=RETURN_VERSION)
                pd.testing.assert_frame_equal(actual.reindex(columns=clean.columns), clean, check_dtype=False)
                np.testing.assert_allclose(actual['ic'].to_numpy(dtype=float), [-1.0, 1.0])
                retained = after.loc[after.date.isin(old.date), list(old.columns)].reset_index(drop=True)
                pd.testing.assert_frame_equal(retained, old)

    def test_corrected_quotes_reach_cne5_and_labels_without_migrating_trusted_history(self):
        import numpy as np
        import pandas as pd

        from src.data import DATAVENDOR
        from src.res.derived.labels import ClassicLabelsUpdater
        from src.data.util import INFO
        from src.data.util.prices import adjusted
        from src.data.util.prices.listing import update_listing_prices
        from src.proj import CALENDAR, Const, DB, PATH
        from src.proj.db.interface.db_path import DBPath
        from src.res.risk import TuShareCNE5_Calculator
        from src.ops.rollback.risk import risk_model_stage
        from src.ops.rollback.labels import label_stage
        from src.ops.rollback.listing import listing_price_stage
        from src.ops.rollback.quotes import quote_stage

        ids = pd.Index(np.arange(1, 151), name='secid')
        names = Const.Factor.RISK.common
        rng = np.random.default_rng(9)
        weights = pd.DataFrame(rng.normal(size=(len(ids), len(names))), index=ids, columns=names)
        weights['market'] = 1.0
        industries = Const.Factor.RISK.indus
        weights[industries] = np.eye(len(industries))[np.arange(len(ids)) % len(industries)]
        estimates = weights[['market']].assign(estuniv=1, weight=1.0)
        self.enterContext(patch.object(TuShareCNE5_Calculator, 'RISK_WINDOW', 128))
        self.enterContext(patch.object(TuShareCNE5_Calculator, 'get_estuniv', return_value=estimates))
        self.enterContext(patch.object(TuShareCNE5_Calculator, 'get_industry', return_value=weights[Const.Factor.RISK.indus]))
        self.enterContext(patch.object(TuShareCNE5_Calculator, 'get_style', side_effect=lambda date, name: weights[name]))
        self.addCleanup(DBPath.instance_cache.clear)
        self.addCleanup(DATAVENDOR.TRADE.clear_all)
        dates = [self.window.source_start, self.window.cutoff]
        self.window = rollback_control.RollbackWindow(
            self.window.trusted, dates[0], dates[-1], int(CALENDAR.td(dates[0], -21)),
        )
        self.enterContext(patch.object(CALENDAR, 'update_to', return_value=dates[-1]))
        self.enterContext(patch.object(INFO, 'mask_list_dt', side_effect=lambda frame: frame))
        self.addCleanup(DATAVENDOR.RISK.clear_all)
        keys = ('tushare_cne5_exp', 'tushare_cne5_coef', 'tushare_cne5_res', 'tushare_cne5_cov', 'tushare_cne5_spec')
        history = [int(date) for date in CALENDAR.trailing(self.window.trusted, 128)]
        self.assertIn(self.window.trusted, history)
        historic_factors = rng.normal(scale=0.01, size=(len(history), len(names)))
        historic_residuals = rng.normal(scale=0.01, size=(len(history), len(ids)))
        close_changes = [rng.normal(scale=0.02, size=len(ids)) for _ in dates]
        def quotes(change, price):
            return pd.DataFrame({'secid': ids, 'pctchange': change, 'volume': 100.0, 'adjfactor': 1.0,
                                 'preclose': price, **dict.fromkeys(adjusted.PRICE_COLS, price)})

        old = quotes(close_changes[0], 14.0)
        corrected = quotes(close_changes[0] * 10 + np.linspace(-1, 1, len(ids)), 18.0)
        last = quotes(close_changes[1], 16.0)
        expected: dict[tuple[str, int], pd.DataFrame] = {}
        labels_expected: dict[tuple[str, int], pd.DataFrame] = {}

        for root in (self.root.parent / 'clean-risk-reference', self.root):
            with patch.object(PATH, 'db', root):
                DBPath.instance_cache.clear()
                DATAVENDOR.TRADE.clear_all()
                DATAVENDOR.RISK.clear_all()
                description = pd.DataFrame({'secid': ids, 'list_dt': history[0], 'delist_dt': 0})
                DB.save(description, 'information', 'description', vb_level='never')
                for position, date in enumerate(history[-25:]):
                    anchor_quote = quotes(0.0, 10.0 + position / 10)
                    DB.save(anchor_quote, 'trade', 'day', date, vb_level='never')
                    DB.save(anchor_quote[['secid', *adjusted.PRICE_COLS]], 'trade', 'adjprice', date, vb_level='never')
                DB.save(weights.assign(estuniv=1, weight=1.0).reset_index(), 'models', keys[0],
                        self.window.trusted, vb_level='never')
                for index, date in enumerate(history):
                    coefficients = pd.DataFrame({'coef': historic_factors[index], 'tvalue': 1.0})
                    if date != self.window.trusted:
                        coefficients['factor_name'] = names
                    DB.save(coefficients, 'models', keys[1], date, vb_level='never')
                    residuals = pd.DataFrame({'secid': ids, 'resid': historic_residuals[index]})
                    DB.save(residuals, 'models', keys[2], date, vb_level='never')
                for date in dates:
                    DB.save(pd.DataFrame({'secid': ids, 'close': 20.0}), 'trade', 'day_val', date, vb_level='never')
                DB.save(last, 'trade', 'day', dates[-1], vb_level='never')
                DB.save(old if root == self.root else corrected, 'trade', 'day', dates[0], vb_level='never')
                for date in dates:
                    DB.save(adjusted.calc_adjprice(date), 'trade', 'adjprice', date, vb_level='never')
                update_listing_prices()

                if root != self.root:
                    calc = TuShareCNE5_Calculator()
                    for job in ('exposure', 'risk'):
                        for date in dates:
                            calc.update_date(date, job)
                    expected.update({(key, date): DB.load('models', key, date, vb_level='never')
                                     for date in dates for key in keys})
                    for days, lag1, price, key in ClassicLabelsUpdater.label_jobs():
                        for maturity in dates:
                            date = int(CALENDAR.td(maturity, -(days + lag1)))
                            ClassicLabelsUpdater.update_one(date, days, lag1, key, price_type=price)
                            labels_expected[key, date] = DB.load('labels', key, date, vb_level='never')
                    continue

                legacy = DB.path('models', keys[1], self.window.trusted)
                before = legacy.read_bytes()
                previous = TuShareCNE5_Calculator(strict_history=True)
                previous.calculate_outputs(dates[0], 'exposure')
                prior_specific = previous.calc_specific_risk(dates[0])
                risk = risk_model_stage(self.window, ())
                with self.assertRaisesRegex(ValueError, 'requires earlier verified outputs'):
                    self.execute((risk,))

                def verify() -> None:
                    for (key, date), frame in expected.items():
                        pd.testing.assert_frame_equal(DB.load('models', key, date, vb_level='never'), frame)
                    for (key, date), frame in labels_expected.items():
                        pd.testing.assert_frame_equal(DB.load('labels', key, date, vb_level='never'), frame)
                    self.assertEqual(legacy.read_bytes(), before)
                    fixed = DB.load('models', keys[-1], dates[0], vb_level='never')
                    self.assertFalse(np.allclose(fixed['spec_risk'], prior_specific['spec_risk'], atol=1e-12, rtol=0))

                values = tuple(DB.path('trade', 'day_val', date) for date in dates)
                valuations = RollbackStage('fixture-valuations', values, Mock(), Mock())
                plan = (quote_stage(self.window, dict(zip(dates, (corrected, last), strict=True))),
                        valuations, listing_price_stage(self.window), risk, label_stage(self.window))
                self.execute(plan, verify=verify)

    def test_pooling_rebuilds_real_event_weights_and_their_factor_cross_sections(self):
        import numpy as np
        import pandas as pd

        from src.data import DATAVENDOR
        from src.proj import CALENDAR, DB, Dates, PATH
        from src.proj.db.interface.db_path import DBPath
        from src.res.factor.calculator import PoolingFactorUpdater
        from src.res.factor.defs.pooling.level0.weighted.event_momentum import event_factor_momentum
        from src.ops.rollback.pooling import pooling_factor_stage

        days = [self.window.trusted, self.window.source_start, self.window.cutoff]
        next_day = int(CALENDAR.td(days[-1], 1))
        ids = np.arange(1, 151)
        calc = event_factor_momentum()
        self.enterContext(patch.object(event_factor_momentum, 'update_calendar', Dates(days)))
        self.enterContext(patch.object(calc, 'sub_factors', ['lncap', 'lncap_liq']))
        self.enterContext(patch.object(PoolingFactorUpdater, 'calculators', return_value=[calc]))
        self.enterContext(patch.object(DATAVENDOR, 'secid', return_value=ids))
        self.enterContext(patch.object(CALENDAR, 'update_to', return_value=next_day))
        self.addCleanup(DBPath.instance_cache.clear)
        self.addCleanup(DATAVENDOR.TRADE.clear_all)

        expected: dict[int, pd.DataFrame] = {}
        expected_weights: pd.DataFrame = pd.DataFrame()
        for root in (self.root.parent / 'clean-pooling-reference', self.root):
            with patch.object(PATH, 'db', root), patch.object(PATH, 'export', root / 'export'):
                DBPath.instance_cache.clear()
                DATAVENDOR.clear_all()
                DB.save(pd.DataFrame({'date': days, 'high_level_switch': 0}),
                        'market_factor', 'high_level_switch', vb_level='never')
                rebound = pd.DataFrame({'date': [*days, next_day], 'selloff_rebound': [0, 0, 0, int(root == self.root)],
                                        'rebound_start': [*days, days[1]]})
                DB.save(rebound, 'market_factor', 'selloff_rebound', vb_level='never')
                DB.save(pd.DataFrame({'secid': ids, 'close': 10.0 + (len(ids) - ids) / 10}),
                        'trade', 'adjprice', next_day, vb_level='never')
                DB.save(pd.DataFrame({'date': days, 'platform_breakout': [0, 1, 0]}),
                        'market_factor', 'platform_breakout', vb_level='never')
                for date in days:
                    DB.save(pd.DataFrame({'secid': ids, 'lncap': ids.astype(float)}),
                            'stock_factor', 'lncap', date, vb_level='never')
                    DB.save(pd.DataFrame({'secid': ids, 'lncap_liq': -ids.astype(float)}),
                            'stock_factor', 'lncap_liq', date, vb_level='never')
                    close = 10.0 + ids / 100 if date == days[1] else np.full(len(ids), 10.0)
                    DB.save(pd.DataFrame({'secid': ids, 'close': close}),
                            'trade', 'adjprice', date, vb_level='never')
                DB.save(pd.DataFrame({'secid': [1], 'close': [1.0]}),
                        'trade', 'day', days[-1], vb_level='never')
                if root != self.root:
                    calc.update_all_factors(start=days[1], end=days[-1], overwrite=True)
                    expected_weights = calc.load_pooling_weight()
                    expected = {date: calc.load_factor(date) for date in days[1:]}
                    continue

                prior = pd.DataFrame({'date': [*days, next_day], 'lncap': 0.25, 'lncap_liq': 0.75})
                DB.save(prior, 'pooling_weight', calc.db_key, vb_level='never')
                immutable = [DB.path('stock_factor', name, days[0]) for name in calc.sub_factors]
                upstream = [DB.path('market_factor', name)
                            for name in ('high_level_switch', 'selloff_rebound', 'platform_breakout')]
                upstream += [DB.path('stock_factor', name, date) for name in calc.sub_factors for date in days[1:]]
                upstream += [DB.path('trade', 'adjprice', date) for date in days[1:]]
                immutable.append(DB.path('trade', 'adjprice', days[0]))
                missing_price = [path for path in upstream if path != DB.path('trade', 'adjprice', days[1])]
                with self.assertRaisesRegex(ValueError, 'need verified upstream outputs'):
                    pooling_factor_stage(self.window, verified_inputs=missing_price, immutable_inputs=immutable)
                stage = pooling_factor_stage(self.window, verified_inputs=upstream, immutable_inputs=immutable)
                self.assertIsNotNone(stage)
                assert stage is not None
                frozen_history = {path: path.read_bytes() for path in immutable}
                self.execute((RollbackStage('fixture-upstream-factors', tuple(upstream), Mock(), Mock()), stage))
                published = calc.load_pooling_weight()
                affected = published.date.isin(days[1:])
                self.assertFalse(published.loc[affected, 'lncap'].eq(0.25).all())
                pd.testing.assert_frame_equal(published.loc[affected].reset_index(drop=True), expected_weights)
                pd.testing.assert_frame_equal(published.loc[~affected].reset_index(drop=True),
                                              prior.loc[~affected].reset_index(drop=True))
                for date, frame in expected.items():
                    pd.testing.assert_frame_equal(calc.load_factor(date), frame)
                self.assertEqual({path: path.read_bytes() for path in immutable}, frozen_history)

    def test_bounded_calculation_reads_without_backfilling_missing_factor_inputs(self):
        import pandas as pd

        from src.res.factor.calculator.factor_calc import existing_factor_inputs
        from src.res.factor.defs.stock.level0.behavior.liquidity_cap import lncap

        calc = lncap()
        with (patch.object(calc, 'load_factor', return_value=pd.DataFrame()),
              patch.object(calc, 'calc_and_deploy') as deploy, existing_factor_inputs()):
            with self.assertRaisesRegex(ValueError, 'Existing factor input lncap'):
                calc.stock_factor([self.window.trusted])
            deploy.assert_not_called()

    def test_paths_and_stage_order_are_frozen(self):
        one, two = self.root / 'one', self.root / 'two'
        def write_one() -> None:
            one.write_text('ok')

        def write_two() -> None:
            two.write_text('ok')

        first = RollbackStage('one', (one,), write_one, Mock())
        second = RollbackStage('two', (two,), write_two, Mock())
        with self.assertRaisesRegex(ValueError, 'more than one owner'):
            self.execute((first, RollbackStage('duplicate', (one,), Mock(), Mock())))
        outside = RollbackStage('outside', (self.root.parent / 'outside',), Mock(), Mock())
        with self.assertRaisesRegex(ValueError, 'outside'):
            self.execute((outside,))
        alias = RollbackStage('alias', (self.root / '..' / 'outside',), Mock(), Mock())
        with self.assertRaisesRegex(ValueError, 'outside'):
            self.execute((alias,))
        self.assertFalse(rollback_control.active(self.control))
        with self.assertRaisesRegex(ValueError, 'validation'):
            self.execute((first, second), verify=Mock(side_effect=ValueError('validation')))
        with self.assertRaisesRegex(RuntimeError, 'stage order'):
            self.execute((second, first))
        self.assertTrue(rollback_control.active(self.control))
