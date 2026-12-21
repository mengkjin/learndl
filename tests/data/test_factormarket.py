"""Regression coverage for the daily market context DataBlock."""
from __future__ import annotations

__all__ = []

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.data.preprocess.factor_sequence.context_audit import MARKET_NAMES, RISK_NAMES
from src.data.preprocess.factor_sequence.processors import PrePro_factormarket
from src.data.preprocess.factor_sequence.schema import EVENTS, FACTORS
from src.data.preprocess.processors import PrePros
from src.res.factor.calculator import FactorCalculator


class FactorMarketTest(unittest.TestCase):
    def test_registered_stock_and_market_inputs_are_daily(self):
        stocks = {name.lstrip('-') for name in FACTORS}
        self.assertEqual(len(stocks), 33)
        names = sorted(stocks.union(EVENTS))
        steps = {calc.factor_name: calc.update_step for calc in FactorCalculator.iter(selected_factors=names)}
        self.assertEqual(steps, dict.fromkeys(names, 1))

    def test_market_chunks_have_equal_history_and_validity(self):
        dates = np.asarray(pd.bdate_range('2024-01-01', periods=145).strftime('%Y%m%d'), dtype=int)
        risk = pd.DataFrame({name: np.arange(len(dates), dtype=float) for name in RISK_NAMES})
        risk['date'] = dates
        risk.loc[130, RISK_NAMES[0]] = np.nan
        quote = pd.DataFrame({'trade_date': dates.astype(str), 'pct_chg': 0.})
        quote.loc[131, 'pct_chg'] = np.nan
        flags = pd.DataFrame({'date': dates, **{event: np.zeros(len(dates)) for event in EVENTS}})
        event = 'high_level_switch'
        flags.loc[59, event] = 1
        flags['source_valid'] = 1
        flags.loc[132, 'source_valid'] = 0
        sources = {('market_daily', 'risk'): risk, ('index_daily', '000985.CSI'): quote}
        sources.update({('market_factor', key): flags for key in EVENTS})

        def trade_range(start, end, kind):
            return dates[(dates >= start) & (dates <= end)]

        with patch('src.data.preprocess.factor_sequence.processors.CALENDAR.updated', return_value=int(dates[-1])), \
                patch('src.data.preprocess.factor_sequence.processors.CALENDAR.range', side_effect=trade_range), \
                patch('src.data.preprocess.factor_sequence.processors.DB.load',
                      side_effect=lambda src, key, **_: sources[src, key]):
            proc = PrePro_factormarket()
            start, split, end = map(int, dates[[0, 120, -1]])
            full = proc.pre_process(start, end, secid=np.array([1, 2, 3]))
            chunk = proc.pre_process(split, end)
            prefix = proc.pre_process(start, split)

        self.assertIn('factormarket', PrePros.enabled_keys())
        self.assertEqual(tuple(full.shape), (1, len(dates), 1, 30))
        self.assertEqual(full.feature.tolist(), [f'{c}{s}' for c in MARKET_NAMES for s in ('', '__valid')])
        self.assertTrue(torch.equal(full.values[:, 120:], chunk.values))
        self.assertTrue(torch.equal(full.values[:, :121], prefix.values))
        self.assertTrue(torch.isfinite(full.values).all())

        def value(date_index: int, name: str) -> float:
            return float(full.values[0, date_index, 0, full.feature.tolist().index(name)])

        self.assertEqual(value(59, RISK_NAMES[0] + '__valid'), 0)
        self.assertEqual(value(60, RISK_NAMES[0] + '__valid'), 1)
        self.assertEqual(value(130, RISK_NAMES[0] + '__valid'), 0)
        self.assertEqual(value(130, 'market_up__valid'), 1)
        self.assertEqual(value(131, 'market_up__valid'), 0)
        self.assertEqual(value(132, event + '__valid'), 0)
        self.assertEqual(value(133, event + '__age__valid'), 0)
        self.assertEqual(value(131, event + '__age__valid'), 1)
