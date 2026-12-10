"""Cover annual publication, partial cache hits and retirement of the shared snapshot."""

from contextlib import ExitStack
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.res.factor.fmp import annual_inputs as annual
from src.res.factor.fmp.generator_array import Inputs
from src.res.factor.util.classes.analysis_inputs import CURRENT, return_label_scope, return_labels, risk_industry_labels
from src.res.factor.util.classes.universe import Universe


class AnnualInputsTest(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.interim = Path(temporary.name)
        self.root = self.interim / 'annual_portfolio_inputs'
        self.scope = ExitStack()
        self.addCleanup(self.scope.close)
        self.scope.enter_context(patch.object(annual.PATH, 'interim', self.interim))
        self.dates = [20241230, 20241231, 20250102]
        self.scope.enter_context(patch.object(annual, 'available_dates', side_effect=lambda: self.dates))
        self.scope.enter_context(patch.object(annual.CALENDAR, 'td', return_value=20241231))
        self.scope.enter_context(patch.object(annual.DATAVENDOR, 'td', side_effect=self.offset))
        self.scope.enter_context(patch.object(annual.DATAVENDOR.INFO, 'clear_all'))
        self.scope.enter_context(patch.object(annual.DATAVENDOR.TRADE, 'clear_all'))
        self.scope.enter_context(patch.object(annual, '_market', side_effect=self.market))
        self.scope.enter_context(patch.object(annual, '_membership', side_effect=self.membership))

    @staticmethod
    def offset(date, shift=0):
        if not shift:
            return date
        return {20241230: 20241231, 20241231: 20250102, 20250102: 20250103, 20250103: 20250106}[date]

    @staticmethod
    def market(dates):
        return pd.DataFrame({
            'date': dates, 'secid': 1, 'industry': 'coal',
            'return_open': .1, 'return_close': .2, 'return_vwap': .3,
        })

    @staticmethod
    def membership(dates):
        return pd.DataFrame(dict(date=dates, secid=1, st=False, lowprice=False, bse=False, loser=False, warnst=False))

    def test_missing_date_uses_only_daily_input_and_never_calls_builder(self):
        annual.rebuild()
        before = (self.root / 'current').read_bytes()
        with (self.reader([20241230, 20250103]) as reader,
              patch.object(annual, 'rebuild') as build,
              patch.object(annual.DATAVENDOR, 'get_quote_ret',
                           return_value=pd.DataFrame({'ret': [.4]}, index=pd.Index([2], name='secid'))) as quotes,
              patch.object(Universe, 'get_universe_df', return_value=self.membership([20250103])) as raw):
            self.assertIs(CURRENT.get(), reader)
            provider = Inputs(reader)
            np.testing.assert_array_equal(provider.quote(20241230).returns, [.2])
            np.testing.assert_array_equal(provider.quote(20250103).returns, [.4])
            quotes.assert_called_once_with(20250103, 20250106, 'close', 'close', portfolio=True)
            pool = reader.universe([20241230, 20250103], Universe('top-1000'))
            self.assertEqual(set(pool.ports), {20241230, 20250103})
            raw.assert_called_once_with(20250103, write_cache=False)
            build.assert_not_called()
        self.assertIsNone(CURRENT.get())
        self.assertEqual((self.root / 'current').read_bytes(), before)

    @staticmethod
    def reader(dates):
        return annual.AnnualPortfolioInputs.activate(dates)

    def test_daily_rebuild_crosses_year_and_existing_reader_survives_unlink(self):
        self.dates = self.dates[:2]
        self.assertEqual(annual.rebuild(), [2024])
        old = self.root / (self.root / 'current').read_text()
        with self.reader([20241231]) as reader:
            self.dates.append(20250102)
            self.assertEqual(annual.rebuild(daily=True), [2024, 2025])
            self.assertFalse(old.exists())
            np.testing.assert_array_equal(Inputs(reader).quote(20241231).returns, [.2])
            self.assertTrue(annual.verify())
        with patch.object(annual.CALENDAR, 'td', return_value=20250102):
            self.assertEqual(annual.rebuild(daily=True), [2025])
        self.assertTrue(annual.verify())

    def test_failed_builder_keeps_previous_generation(self):
        annual.rebuild()
        pointer = (self.root / 'current').read_bytes()
        with patch.object(annual, '_membership', side_effect=OSError('disk failure')):
            with self.assertRaisesRegex(OSError, 'disk failure'):
                annual.rebuild([2025])
        self.assertEqual((self.root / 'current').read_bytes(), pointer)
        self.assertEqual(len(list(self.root.glob('generation-*'))), 1)
        self.assertTrue(annual.verify())

    def test_market_partition_missing_a_day_fails_verification(self):
        annual.rebuild()
        folder = self.root / (self.root / 'current').read_text()
        path = folder / '2024-market.feather'
        pd.read_feather(path).iloc[:1].to_feather(path)
        with self.assertRaisesRegex(ValueError, 'Missing trading dates'):
            annual.verify()

    def test_required_prepared_universe_checked_even_with_annual_coverage(self):
        annual.rebuild()
        source = Universe('top-1000', prepared_root=self.interim / 'absent', prepared_mode='required')
        with self.reader(self.dates) as reader, self.assertRaisesRegex(FileNotFoundError, 'no prepared universe'):
            reader.universe(self.dates, source)

    def test_missing_prices_are_not_fabricated_as_zero(self):
        with patch.object(annual, '_market', side_effect=lambda ds: self.market(ds).assign(return_close=np.nan)):
            annual.rebuild()
        with self.reader([20241230]) as reader:
            self.assertIsNone(reader.quote(20241230, 20241231, 'close'))
            self.assertIsNone(reader.quote(20241230, 20250102, 'open'))
            industry = reader.industry(20241230)
            assert industry is not None
            self.assertEqual(industry.loc[1, 'indus'], 'coal')

    def test_migration_preserves_old_cache_until_replacement_is_verified(self):
        path = Path(__file__).resolve().parents[1] / 'scripts/.version_patch/0.7.30/001_annual_portfolio_inputs.py'
        spec = spec_from_file_location('portfolio_patch', path)
        assert spec is not None and spec.loader is not None
        migration = module_from_spec(spec)
        spec.loader.exec_module(migration)
        legacy = self.interim / 'training_analysis_snapshot'
        legacy.mkdir()
        (legacy / 'current.json').write_text('{}')
        with patch.object(annual, 'verify', return_value=False):
            with self.assertRaisesRegex(ValueError, 'verification failed'):
                migration.apply(None)
        self.assertTrue(legacy.is_dir())
        with patch.object(annual, 'rebuild', wraps=annual.rebuild) as build:
            migration.apply(None)
            migration.apply(None)
            build.assert_not_called()
        self.assertTrue(migration.verify(None))
        self.assertFalse(legacy.exists())


class LiveEvaluationInputTest(TestCase):
    def test_no_exposure_is_unknown(self):
        exposure = pd.DataFrame({'petro': [np.nan, 0., 1.], 'coal': [np.nan, 0., 0.]})
        self.assertEqual(risk_industry_labels(exposure).tolist(), ['unknown', 'unknown', 'petro'])

    def test_batched_industry_uses_one_source_load_with_same_point_in_time_rules(self):
        info = annual.DATAVENDOR.INFO
        history = pd.DataFrame({'secid': [1, 1, 2], 'in_date': [20241230, 20250102, 20250102],
                                'indus': ['coal', 'petro', 'finance']})
        dates = [20241230, 20250102]
        with (patch.object(info, 'ensure_initiation') as load,
              patch.object(info, '_indus_data', history, create=True)):
            actual = list(info.iter_daily_industry(dates))
            load.assert_called_once()
            for date, frame in actual:
                pd.testing.assert_frame_equal(frame, info.get_indus(date))
        self.assertEqual(actual[0][1].indus.to_dict(), {1: 'coal'})
        self.assertEqual(actual[1][1].indus.to_dict(), {1: 'petro', 2: 'finance'})

    def test_labels_are_only_cached_in_memory_within_evaluation(self):
        result = pd.DataFrame({'ret': [.1]})
        with patch.object(annual.DATAVENDOR, 'nday_fut_ret', return_value=Mock(to_dataframe=lambda: result)) as load:
            with return_label_scope():
                self.assertIs(return_labels([1], [20241230], (10, 2, 'close')), result)
                self.assertIs(return_labels([1], [20241230], (10, 2, 'close')), result)
                load.assert_called_once()
            return_labels([1], [20241230], (10, 2, 'close'))
            self.assertEqual(load.call_count, 2)
