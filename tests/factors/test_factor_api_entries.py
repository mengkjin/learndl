"""Verify the supported factor API and that old operations cannot be discovered."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from src.api.contract import APIEndpoint
from src.api.pkgs.factor import FactorAPI
from src.api.pkgs.update import UpdateAPI
from src.proj import Base
from src.res.factor.api import FactorUpdaterAPI
from src.res.factor.calculator import StockFactorUpdater


class FactorAPIEntryTest(unittest.TestCase):
    def test_retired_operations_are_absent_from_python_and_discovery(self):
        removed = (
            'rollback_stock_factors', 'rollback_market_factors', 'rollback_affiliate_factors',
            'rollback_pooling_factors', 'rollback_factor_stats', 'recalculate_all_factors',
        )
        api = {entry.qualname for entry in APIEndpoint.iter_with_schema(exposed=False)}
        prefix = 'src.api.pkgs.factor.FactorAPI.'
        for name in removed:
            with self.subTest(method=name):
                self.assertFalse(hasattr(FactorAPI, name))
                self.assertNotIn(prefix + name, api)
        for name in ('rollback', 'recalculate'):
            self.assertFalse(hasattr(FactorUpdaterAPI, name))
        for name in ('update_stock_factors', 'update_market_factors', 'update_affiliate_factors',
                     'update_pooling_factors', 'update_factor_stats'):
            self.assertIn(prefix + name, api)
        self.assertTrue(callable(UpdateAPI.rollback))

    def test_selected_repair_executes_only_requested_known_factors(self):
        with (patch.object(StockFactorUpdater, 'factors', return_value=['lncap', 'turnover']),
              patch.object(StockFactorUpdater, 'process_jobs', return_value=Base.UpdateFlag.SUCCESS) as run):
            result = StockFactorUpdater.fix(['lncap', 'unregistered'], start=20261214, end=20261215)
        self.assertEqual(result, Base.UpdateFlag.SUCCESS)
        run.assert_called_once_with(selected_factors=['lncap'], overwrite=True, start=20261214,
                                    end=20261215, timeout=-1)
