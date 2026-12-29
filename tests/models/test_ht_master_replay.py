"""Tests for branch support, execution constraints and the frozen replay protocol."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.api.pkgs.model import ModelAPI
from src.ops.tasks.recorder import BackendTaskRecorder
from src.shared.numeric.ht_master import integer_list
from src.proj import CALENDAR, Const, PATH
from src.proj.db import Load
from src.res.model.analytic.ht_master import engine
from src.res.model.analytic.ht_master.metrics import diagnose, segment
from src.res.model.analytic.ht_master.portfolio import Book, execution
from src.res.model.analytic.ht_master.signals import BRANCHES, combine, daily_controls
from src.res.model.core.model_path import ModelPath
from src.res.model.workflow.model_update import automatic_model_policy

__all__ = []


class HTMReplayTest(unittest.TestCase):
    def test_union_support_and_equal_weight_after_averaging(self):
        ids = pd.Index([1,2,3,4])
        a = pd.DataFrame({'seed1': [1.,2.,3.], 'seed2': [5.,np.nan,7.]}, index=[1,2,3])
        b = pd.DataFrame({'seed1': [0., 1.]}, index=[1,3])
        result = combine({'htm_pv1': a, 'htm_a158_gru': b}, ids)
        avg = pd.Series([3.,2.,5.])
        z = (avg - avg.mean()) / avg.std(ddof=0)
        self.assertAlmostEqual(result.htm_combined.to_numpy()[0], (z[0]-1.)/2)
        self.assertAlmostEqual(result.htm_combined.to_numpy()[1], z[1])
        self.assertEqual(result.branches.tolist(), [2,1,2,0])
        self.assertEqual(result.htm_pv1_seeds.tolist(), [2,1,2,0])
        self.assertTrue(pd.isna(result.htm_combined.at[4]))
        self.assertFalse(result.all_nine.any())
        with self.assertRaises(ValueError):
            combine({'vendor': a}, ids)

    def test_next_close_limits_and_costs(self):
        bars = pd.DataFrame({'close': [10.,10.], 'adjfactor': 1., 'volume': 1.,
                             'status': 1., 'limit': [0.,1.]})
        book = Book(commission=.0003, slippage=.001)
        first = book.step(20240102, execution(bars), pd.Index([0,1]))
        self.assertEqual(book.shares.index.tolist(), [0])
        self.assertAlmostEqual(first['net'], -.5 * .0013)
        bars.loc[0,'close'] = 11.
        bars.loc[0,'status'] = 0
        stalled = book.step(20240103, execution(bars), pd.Index([1]))
        self.assertEqual(stalled['net'], 0.)
        self.assertEqual(stalled['frozen'], 1)
        bars.loc[0,'status'] = 1
        bars.loc[0,'limit'] = -1
        locked = book.step(20240104, execution(bars), pd.Index([1]))
        self.assertEqual(locked['turnover'], 0.)
        self.assertGreater(locked['net'], 0.)
        bars.loc[0,'limit'] = 0.
        nav = book.nav
        sold = book.step(20240105, execution(bars), pd.Index([1]))
        self.assertAlmostEqual(sold['cost'], .55*.0018/nav)
        self.assertTrue(book.shares.empty)

    def test_cli_selections(self):
        for value in ('42', '42,43', "'42,43'", '[42,43]'):
            self.assertEqual(integer_list(BackendTaskRecorder.coerce_argument(value)),
                             (42,) if value == '42' else (42, 43))

    def test_manual_only_and_seed_order(self):
        self.assertFalse(automatic_model_policy(ModelPath('nn@ht_master@htm_pv1@3')))
        trainer = Mock()
        trainer.base_path.model_name_index = 3
        with patch.object(ModelAPI, 'schedule_model', return_value=trainer) as call:
            ModelAPI.train_ht_master(seeds=(42,43))
            self.assertEqual([x.args[0] for x in call.call_args_list], [f'ht_master/{k}' for k in BRANCHES]*2)
            self.assertEqual([x.kwargs['override']['env.random_seed'] for x in call.call_args_list],
                             [42]*9+[43]*9)

    def test_common_support_and_boundaries(self):
        self.assertEqual([segment(d) for d in (20250422,20250423,20261116,20261117)],
                         ['development','holdout','holdout','post'])
        rng = np.random.default_rng(3)
        scores = pd.DataFrame({'vendor': rng.normal(size=300), 'price_volume_nn': rng.normal(size=300)})
        scores['copy'] = scores.vendor
        risk = pd.DataFrame(0., index=scores.index, columns=list(Const.Factor.RISK.indus))
        risk['size'] = rng.normal(size=300)
        result = diagnose(scores, risk, {10: -scores.vendor}, ['copy'])['copy']
        self.assertEqual(result['overlap50'], 50)
        self.assertAlmostEqual(result['rank_ic10'], -1.)
        self.assertAlmostEqual(result['residual_corr'], 1.)
        for key in ['htm_combined','gru_day_V1','df_scores_v3','hy_scores_v5']:
            scores[key] = scores.vendor
        scores['vendor'] = np.nan
        controls = daily_controls(20261117, scores)
        self.assertTrue(controls.daily_original.isna().all())
        self.assertTrue(controls.daily_rebuilt.notna().all())

    def test_replay_never_reads_future_quotes(self):
        dates = CALENDAR.range(20250414, 20250425).tolist()
        stocks = pd.Index(np.arange(61), name='secid')
        bars = pd.DataFrame({'close': 10., 'adjfactor': 1., 'volume': 1., 'status': 1.,
                             'limit': 0.}, index=stocks).reset_index()
        risk = pd.DataFrame(0., index=stocks, columns=list(Const.Factor.RISK.indus))
        risk['size'] = 1.
        def read(src, key, date, **kwargs):
            self.assertIn(date, dates)
            if src == 'trade':
                return bars
            if src == 'models':
                return risk.reset_index()
            return pd.DataFrame()
        sample = pd.DataFrame({'s': np.arange(61.)}, index=stocks)
        with TemporaryDirectory() as root, patch.object(PATH, 'rslt_custom', Path(root)), \
                patch.object(engine.DB, 'max_date', return_value=dates[-1]), \
                patch.object(engine.DB, 'load', side_effect=read), \
                patch.object(engine, 'cached_listing_description', return_value=bars.assign(list_dt=20240101)), \
                patch.object(engine, '_resolve', return_value=({}, pd.DataFrame({'seed':[42]}))), \
                patch.object(engine, '_regimes', return_value=dict.fromkeys(dates,'up')), \
                patch.object(engine, '_inputs', return_value={'htm_pv1':dict.fromkeys(dates,sample)}) as inputs:
            path = ModelAPI.evaluate_ht_master(dates[0], dates[-1], baselines={})
            self.assertIs(inputs.call_args.args[2], True)
            daily = Load.df(path / 'daily.csv')
            group = daily.loc[daily.signal == 'htm_combined']
            self.assertTrue(group.rank_ic10.isna().all())
            self.assertTrue(group.net.tail(1).isna().all())
            self.assertTrue((group['count'] == len(stocks)).all())
            self.assertEqual(len(Load.df(path / 'signals_2025.feather')), len(dates) * len(stocks))
