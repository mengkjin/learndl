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
from src.res.universe import PreparedUniverse, UniverseMembers
assert 'src.res.portfolio' not in sys.modules
from src.res.portfolio import Port, Portfolio, Benchmark, Universe
assert 'src.res.risk.risk_model' not in sys.modules
from src.res.portfolio import PortfolioAccountant, BaseConditioner
assert issubclass(Benchmark, Portfolio)
for name in ('src.res.factor', 'src.res.model', 'src.res.derived', 'src.data.update', 'src.data.download'):
    assert name not in sys.modules, name
"""],
            cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_index_members_are_filtered_before_weighting_and_keep_overlaps(self):
        from tempfile import TemporaryDirectory
        from src.proj import DB, Dates, Save
        from src.res.portfolio import Benchmark, Universe
        from src.res.universe import UniverseExclusions, UniverseMembers

        day = 20240104
        raw = {
            'csi300': pd.DataFrame(dict(secid=[1, 2, 3], weight=[.2, .3, .5])),
            'csi500': pd.DataFrame(dict(secid=[2, 4], weight=[.1, .9])),
        }
        with (TemporaryDirectory() as folder, patch.dict(Benchmark._instance_dict, clear=True),
              patch.dict(UniverseMembers._cache_universes, clear=True),
              patch.object(DB, 'path', return_value=Path(folder) / 'missing'),
              patch.object(DB, 'dates', return_value=Dates(day)),
              patch.object(DB, 'load', side_effect=lambda table, key, d, **kw: raw[key]),
              patch.object(DB, 'save') as projected, patch.object(Save, 'df') as daily,
              patch('src.res.portfolio.portfolio.exclude_inactive', side_effect=lambda df, *a, **kw: df),
              patch('src.res.portfolio.portfolio.cached_listing_description'),
              patch.object(UniverseExclusions, 'get_exclusion_list',
                           side_effect=lambda key, d, **kw: [3] if key == 'st' else [])):
            source = Universe('csi300+csi500')
            members = source.members(day, 'st', write_cache=False)
            self.assertEqual(members.columns.tolist(), ['date', 'secid'])
            self.assertEqual(members.secid.tolist(), [1, 2, 2, 4])
            port = source.get(day, 'st', write_cache=False).item()
            self.assertEqual(port.secid.tolist(), [1, 2, 4])
            self.assertEqual(port.weight.tolist(), [.25, .5, .25])
            projected.assert_not_called()
            daily.assert_not_called()
            source.get(day, 'st')
            self.assertEqual(projected.call_count, 2)
            daily.assert_called_once()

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
