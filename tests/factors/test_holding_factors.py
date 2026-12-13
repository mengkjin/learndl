"""Exercise fund disclosure revisions and the single-date holding family."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase
from unittest.mock import call, patch

import pandas as pd
import polars as pl

from src.res.factor.calculator.factor_calc import FactorCalculator
from src.res.factor.calculator.factor_families import factor_family
from src.res.factor.defs.stock.level0.moneyflow import _holding_inputs as inputs
from src.res.factor.defs.stock.level0.moneyflow import holding

DAY = 20241203
Q2 = 20240630
Q3 = 20240930
FUNDS = ['F1', 'F2']


def _reports(period: int, rows: list[tuple[str, int, str, int, float]]) -> pl.DataFrame:
    frame = pl.DataFrame(rows, schema=['fund_id', 'secid', 'symbol', 'ann_date', 'mkv'], orient='row')
    return frame.with_columns(end_date=pl.lit(period), amount=pl.col('mkv') / 10,
                              stk_mkv_ratio=pl.col('mkv') / 100, stk_float_ratio=pl.col('mkv') / 1000)


class HoldingDisclosureTest(TestCase):
    def test_renamed_security_counts_once_and_overseas_symbols_remain_distinct(self):
        rows = _reports(Q2, [
            ('F1', 920985, '835985.BJ', 20240720, 100.),
            ('F1', 920985, '920985.BJ', 20240829, 125.),
            ('F1', -1, '0123.HK', 20240720, 80.),
            ('F1', -1, '0456.HK', 20240720, 75.),
        ])
        versions = inputs._prepare_disclosures(rows, Q2)
        for day, expected in [(20240720, 100.), (20240829, 125.)]:
            visible = inputs._visible_positions(versions, day, FUNDS)
            self.assertEqual(visible.height, 3)
            self.assertEqual(inputs._top_positions(visible)['mkv'].to_list(), [expected])

    def test_disclosures_are_resolved_by_position_and_asof(self):
        rows = _reports(Q2, [
            ('F1', 101, '101.SZ', 20240720, 100),
            ('F1', 101, '101.SZ', 20240720, 100),
            ('F1', 101, '101.SZ', 20240829, 800),
            ('F1', 102, '102.SZ', 20240720, 200),
            ('F1', 102, '102.SZ', 20240801, 400),
            ('F1', 102, '102.SZ', 20240801, 500),
            ('F1', 102, '102.SZ', 20240829, 600),
            ('F1', 103, '103.SZ', 20240720, 300),
            ('F1', 104, '104.SZ', 20240829, 900),
        ])
        wanted = [
            (20240719, {}),
            (20240720, {101: 100, 102: 200, 103: 300}),
            (20240801, {101: 100, 103: 300}),
            (20240829, {101: 800, 102: 600, 103: 300, 104: 900}),
        ]
        for raw in (rows, rows.sample(fraction=1, shuffle=True, seed=5)):
            with patch.object(inputs.Logger, 'warning') as warning:
                versions = inputs._prepare_disclosures(raw, Q2)
                warning.assert_called_once()
            for day, expected in wanted:
                with self.subTest(day=day):
                    visible = inputs._visible_positions(versions, day, FUNDS)
                    top = inputs._top_positions(visible)
                    self.assertEqual(dict(top.select('secid', 'mkv').iter_rows()), expected)

    def test_top_ten_ranks_only_visible_positions_and_includes_overseas_before_filter(self):
        domestic = [('F1', i, f'{i}.SZ', 20240720, 100.) for i in range(1, 11)]
        raw = _reports(Q2, domestic + [
            ('F1', -1, '0123.HK', 20240720, 110.),
            ('F1', -1, '0456.HK', 20240720, 115.),
            ('F1', 11, '11.SZ', 20240829, 1000.),
        ])
        versions = inputs._prepare_disclosures(raw.sample(fraction=1, shuffle=True, seed=6), Q2)
        visible = inputs._visible_positions(versions, 20240720, FUNDS)
        self.assertListEqual(list(inputs._top_positions(visible)['secid']), list(range(1, 9)))
        later = inputs._visible_positions(versions, 20240829, FUNDS)
        self.assertListEqual(list(inputs._top_positions(later)['secid']), [11, *range(1, 8)])

    def test_missing_numeric_fields_are_filled_after_version_comparison(self):
        raw = _reports(Q2, [
            ('F1', 101, '101.SZ', 20240720, float('nan')),
            ('F1', 102, '102.SZ', 20240720, float('nan')),
            ('F1', 102, '102.SZ', 20240720, 0.),
        ])
        with patch.object(inputs.Logger, 'warning'):
            versions = inputs._prepare_disclosures(raw, Q2)
        top = inputs._top_positions(inputs._visible_positions(versions, 20240720, FUNDS))
        self.assertEqual(list(top.select('secid', 'mkv').iter_rows()), [(101, 0.)])

    def test_quarter_cache_refreshes_when_the_source_version_changes(self):
        original = _reports(Q2, [('F1', 101, '101.SZ', 20240720, 100.)])
        refreshed = original.with_columns(mkv=pl.lit(120.))
        self.addCleanup(inputs._quarter_disclosures.cache_clear)
        with patch.object(inputs.DB, 'load_pl', side_effect=[original, refreshed]) as load:
            first = inputs._quarter_disclosures(Q2, (1, 1, 1))
            self.assertIs(first, inputs._quarter_disclosures(Q2, (1, 1, 1)))
            second = inputs._quarter_disclosures(Q2, (2, 1, 1))
        self.assertEqual(load.call_count, 2)
        self.assertEqual(first['mkv'][0], 100)
        self.assertEqual(second['mkv'][0], 120)


class HoldingFamilyTest(TestCase):
    def setUp(self):
        metadata = pd.DataFrame({'fund_id': ['F1', 'F2'], 'list_date': [20200101, 20241001],
                                 'delist_date': [99991231, 99991231]})
        self.enterContext(patch.object(inputs, '_eligible_funds', return_value=metadata))
        self.enterContext(patch.object(inputs, '_file_stamp', return_value=(0, 0, 0)))
        q2 = _reports(Q2, [
            ('F1', 101, '101.SZ', 20240720, 100),
            ('F1', 102, '102.SZ', 20240720, 40),
            ('F1', 103, '103.SZ', 20240720, 30),
            ('F2', 101, '101.SZ', 20240820, 120),
        ])
        q3 = _reports(Q3, [
            ('F1', 101, '101.SZ', 20241020, 80),
            ('F1', 102, '102.SZ', 20241020, 50),
            ('F1', 102, '102.SZ', 20241020, 60),
            ('F1', 104, '104.SZ', 20241020, 65),
        ])
        with patch.object(inputs.Logger, 'warning'):
            frames = {period: inputs._prepare_disclosures(frame, period) for period, frame in [(Q2, q2), (Q3, q3)]}
        self.quarters = self.enterContext(patch.object(inputs, '_quarter_disclosures',
                                                      side_effect=lambda period, _: frames[period]))
        self.market = self.enterContext(patch.object(inputs.DATAVENDOR.TRADE, 'get_val', return_value=pd.DataFrame(
            {'secid': [101, 102, 103, 104], 'circ_mv': [100, 100, 50, 150]})))
        self.enterContext(patch.object(inputs.DATAVENDOR, 'secid', return_value=pd.Index([101, 102, 103, 104], name='secid')))

    def test_registered_family_shares_current_previous_and_market_inputs(self):
        FactorCalculator.import_definitions()
        family = factor_family('holding_top_addnum')
        self.assertEqual(family.name, 'holding')
        self.assertCountEqual(family.members, [f.factor_name for f in FactorCalculator.iter(category1='holding')])

        with family.context(DAY, family.members):
            shared = inputs.holding_inputs(DAY)
            factors = {name: FactorCalculator.get(name).calc_factor(DAY).set_index('secid')[name]
                       for name in family.members}
            self.assertNotIn(102, shared.full.positions['secid'].values)
            self.assertIs(shared, inputs.holding_inputs(DAY))
        self.assertCountEqual(self.quarters.call_args_list, [call(Q3, (0, 0, 0)), call(Q2, (0, 0, 0))])
        self.market.assert_called_once_with(DAY)
        self.assertEqual(factors['holding_top_addnum'].loc[101], 0)
        self.assertAlmostEqual(factors['holding_top_addmv'].loc[101], -20 / 10**8)
        self.assertAlmostEqual(factors['holding_mv'].loc[101], 200 / 10**8)
        self.assertEqual(factors['holding_num'].loc[101], 2)
        self.assertAlmostEqual(factors['holding_rel_median'].loc[101], 1 / 25)
        self.assertAlmostEqual(factors['holding_mv_ratio'].loc[101], 0.2)
        for name, result in factors.items():
            pd.testing.assert_series_equal(FactorCalculator.get(name).calc_factor(DAY).set_index('secid')[name], result)

    def test_context_is_date_bound_thread_local_and_reset_on_failure(self):
        names = ('holding_top_num',)
        family = factor_family(names[0])
        with self.assertRaisesRegex(RuntimeError, 'attempt failed'), family.context(DAY, names):
            shared = inputs.holding_inputs(DAY)
            self.assertIsNot(shared, inputs.holding_inputs(DAY + 1))

            def in_thread():
                with family.context(DAY, names):
                    return inputs.holding_inputs(DAY)

            with ThreadPoolExecutor(max_workers=1) as pool:
                self.assertIsNot(shared, pool.submit(in_thread).result())
            raise RuntimeError('attempt failed')
        self.assertIsNot(shared, inputs.holding_inputs(DAY))

    def test_single_top_factor_leaves_unneeded_inputs_lazy(self):
        name = 'holding_top_num'
        with factor_family(name).context(DAY, (name,)):
            holding.holding_top_num().calc_factor(DAY)
        self.quarters.assert_called_once_with(Q3, (0, 0, 0))
        self.market.assert_not_called()
