"""Check research domain isolation, old imports and portfolio semantics."""
from __future__ import annotations

import subprocess
import sys
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.res.portfolio import Port, Portfolio
from src.res.universe import Universe

__all__ = ['PortfolioDomainTest']


class PortfolioDomainTest(unittest.TestCase):
    def test_portfolio_and_universe_do_not_bootstrap_factor_or_jobs(self):
        result = subprocess.run(
            [sys.executable, '-B', '-c', """
import sys
from src.res.portfolio import Port, Portfolio, Benchmark
from src.res.universe import Universe, PreparedUniverse
assert 'src.res.risk.risk_model' not in sys.modules
from src.res.portfolio import PortfolioAccountant, BaseConditioner
assert issubclass(Benchmark, Portfolio)
for name in ('src.res.factor', 'src.res.model', 'src.res.derived', 'src.data.update', 'src.data.download'):
    assert name not in sys.modules, name
"""],
            cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_legacy_module_state_and_exports_are_shared(self):
        for group, domain, modules in (
            ('classes', 'portfolio', ('port', 'portfolio', 'benchmark')),
            ('agency', 'portfolio', ('portfolio_conditioner',)),
            ('classes', 'universe', ('universe', 'prepared_universe')),
        ):
            for name in modules:
                legacy = import_module(f'src.res.factor.core.{group}.{name}')
                current = import_module(f'src.res.{domain}.{name}')
                self.assertIs(legacy, current)
        from src.res.factor import core
        from src.res.portfolio import PortfolioAccountant, PortfolioAccount
        from src.res.portfolio.stats import eval_drawdown
        self.assertIs(core.Port, Port)
        self.assertIs(core.Universe, Universe)
        self.assertIs(core.PortfolioAccount, PortfolioAccount)
        self.assertIs(core.PortfolioAccountant, PortfolioAccountant)
        self.assertIs(core.stats.eval_drawdown, eval_drawdown)

    def test_position_return_and_drift_use_security_keys(self):
        weights = pd.DataFrame({'secid': [1, 2, 1, 3], 'weight': [.2, .4, .4, 0.]})
        port = Port(weights, date=20240103)
        quotes = pd.DataFrame({'secid': [2, 1], 'ret': [-.1, .2]})
        with patch('src.res.factor.core.classes.port.DATAVENDOR') as market:
            market.td.side_effect = int
            market.get_quote_ret.return_value = quotes
            self.assertAlmostEqual(port.fut_ret(20240104), .08)
            evolved = port.evolve_to_date(20240104)
        self.assertAlmostEqual(evolved.value, 1.08)
        np.testing.assert_allclose(evolved.weight, [2 / 3, 1 / 3])
        np.testing.assert_allclose(port.weight, [.6, .4])
        portfolio = Portfolio.from_ports(port, evolved)
        self.assertIsInstance(portfolio.get(20240104), Port)
        np.testing.assert_allclose(portfolio.get(20240104).weight, evolved.weight)
