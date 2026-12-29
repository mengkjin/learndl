"""Check research domain isolation and portfolio semantics."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.res.portfolio import Port, Portfolio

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

    def test_accounts_read_from_portfolios_and_keep_frame_inputs(self):
        from src.res.portfolio import PortfolioAccount

        owner = Portfolio('positions').activate_accountant()
        owner.account.input = [0.02, -0.01]
        account = PortfolioAccount(owner)
        self.assertEqual(account.config, owner.account.config)
        pd.testing.assert_frame_equal(account.df, owner.account.df)
        frame = owner.account.df.assign(account='cash')
        actual = PortfolioAccount(frame).df
        self.assertEqual(actual.loc[actual.model_date >= 0, 'account'].tolist(), ['cash'])

    def test_position_return_and_drift_use_security_keys(self):
        weights = pd.DataFrame({'secid': [1, 2, 1, 3], 'weight': [.2, .4, .4, 0.]})
        port = Port(weights, date=20240103)
        quotes = pd.DataFrame({'secid': [2, 1], 'ret': [-.1, .2]})
        with patch('src.res.portfolio.port.DATAVENDOR') as market:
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
