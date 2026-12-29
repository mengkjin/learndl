"""Verify reusable portfolio construction and explicit factor-aware signal sources."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from tests.factors.test_t50_array import Market

__all__ = ['ConstructionBoundaryTest']


class ConstructionBoundaryTest(TestCase):
    def test_portfolio_without_research_implementations(self):
        subprocess.run(
            [sys.executable, '-B', '-c', """
import sys
from src.res.portfolio.construction.market_inputs import CURRENT
assert 'src.res.portfolio.construction.builder' not in sys.modules
from src.res.portfolio.construction import PortfolioBuilder, select_creator
from src.res.portfolio.analytics import accounts, top, optim
assert select_creator('screen').__name__ == 'ScreeningPortfolioCreator'
assert 'src.res.portfolio.optimizer' not in sys.modules
from src.res.portfolio.optimizer import OptimizedPortfolioCreator
assert select_creator('optim') is OptimizedPortfolioCreator
for name in ('src.res.factor', 'src.res.model', 'src.data.update', 'src.data.download'):
    assert name not in sys.modules, name
from src.res.trading import trading_port
for name in ('src.res.factor.analytic', 'src.res.factor.core.classes.stock_factor'):
    assert name not in sys.modules, name
from src.res.factor.core import StockFactor
factor = object.__new__(StockFactor)
assert factor.select_analytic('Coverage').task_name() == 'coverage'
assert 'src.res.factor.analytic' not in sys.modules
"""],
            cwd=Path(__file__).resolve().parents[2], timeout=60, check=True,
        )

    def test_factor_registry_and_single_task_share_calculators(self):
        from src.proj.bases import TestType
        from src.res.factor.api import FactorTestAPI
        from src.res.factor.core.classes.stock_factor import StockFactor

        for kind in TestType:
            self.assertIs(FactorTestAPI.get_test_class(kind).TEST_TYPE, kind)
        task = object.__new__(StockFactor).select_analytic('Coverage')
        self.assertIn(type(task), FactorTestAPI.get_test_class(TestType.FACTOR).TASK_LIST)

    def test_creator_selection(self):
        from src.proj.bases import TestType
        from src.res.portfolio.construction import generator, select_creator
        from src.res.portfolio.optimizer import OptimizedPortfolioCreator

        for category, creator in (
            (TestType.TOP, generator.TopStocksPortfolioCreator),
            (TestType.REINFORCE, generator.ReinforcePortfolioCreator),
            (TestType.SCREEN, generator.ScreeningPortfolioCreator),
            (TestType.REVSCREEN, generator.RevScreeningPortfolioCreator),
            (TestType.OPTIM, OptimizedPortfolioCreator),
        ):
            self.assertIs(select_creator(category), creator)
        with self.assertRaisesRegex(ValueError, 'Unknown category'):
            select_creator('missing')

    def test_source_is_per_builder_and_no_implicit_risk_preload(self):
        from src.res.core.alpha import AlphaModel, Amodel
        from src.res.portfolio.construction import PortfolioBuilder
        from src.res.portfolio.construction.generator.basic import BasicCreatorConfig
        from src.res.risk.risk_model import RISK_MODEL

        market = Market(days=4)
        with ExitStack() as stack:
            market.install(stack)
            stack.enter_context(patch(
                'src.res.portfolio.construction.generator.basic.rebalance_candidates',
                side_effect=lambda ids, date: ids,
            ))
            seed = market.group(models=2)
            main, second = seed.alpha_models
            date = int(market.dates[0])

            class Source:
                def __init__(self, value: str | AlphaModel | Amodel):
                    if isinstance(value, str):
                        if value != 'external':
                            raise ValueError(value)
                        self.model = second
                    else:
                        self.model = value if isinstance(value, AlphaModel) else value.to_alpha_model()

                def get_alpha_model(self, dates) -> AlphaModel:
                    return self.model

            with patch.object(RISK_MODEL, 'load_models') as preload:
                seed.build()
                builder = PortfolioBuilder(
                    'screen', main, seed.benchmarks[0], sorter='external', alpha_source=Source,
                    vb_level='never',
                ).setup().build(date)
                preload.assert_not_called()
            self.assertGreater(len(builder.port), 0)
            with self.assertRaisesRegex(ValueError, 'alpha_source'):
                BasicCreatorConfig(sorter='external', screener='self').get_sorting_alpha(date, main)

    def test_named_factor_source_is_explicit(self):
        from src.res.factor.core import AlphaComponent
        from src.res.portfolio.construction.generator.basic import BasicCreatorConfig
        from src.res.portfolio.construction.signals import AlphaComposite

        config = BasicCreatorConfig(sorter='pred@old', screener='self', alpha_source=AlphaComponent)
        composite = AlphaComposite('pred@old', alpha_source=AlphaComponent)
        self.assertIsInstance(config.alpha_sorter.alpha_components[0], AlphaComponent)
        self.assertIsInstance(composite.alpha_components[0], AlphaComponent)

    def test_factor_reports_reuse_portfolio_account_tasks(self):
        from src.res.factor.analytic import TopFMPTest, OptimFMPTest
        from src.res.portfolio.analytics import top, optim
        from src.res.portfolio.analytics.accounts import PortfolioAccountManager

        self.assertIs(TopFMPTest.TASK_LIST, top.TASK_LIST)
        self.assertIs(OptimFMPTest.TASK_LIST, optim.TASK_LIST)
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            manager = PortfolioAccountManager(tmp)
            market = Market(days=5)
            market.install(stack)
            account = market.group(models=1).build().total_account()
            task = manager.select_analytic('top', 'perf_curve')
            curve = task.calc(account).calc_rslt
            pd.testing.assert_frame_equal(curve, top.Stat.calc_perf_curve(account), check_exact=True)
            self.assertIsInstance(manager.select_analytic('optim', 'perf_curve'), optim.Perf_Curve)
            self.assertIsInstance(manager.select_analytic('top', 'perf_curve'), top.Perf_Curve)
            self.assertTrue(np.isfinite(curve.to_numpy()).all())
