"""Verify that the audited FCFE replay only replaces the target row."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import pandas as pd

from src.automation.maintenance_jobs.financial_302132 import _publish_value

__all__ = ['Financial302132MaintenanceTest']


class Financial302132MaintenanceTest(unittest.TestCase):
    def test_publish_only_the_audited_value_and_retry_without_rewriting(self):
        name = 'fcfetop_qtr'
        original = pd.DataFrame({'secid': [302132, 123], name: [float('nan'), 9.]})
        unchanged = original.copy()
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'factor.feather'
            path.touch()
            factor = Mock(factor_name=name, db_src='stock_factor', db_key=name)
            factor.target_path.return_value = path
            factor.load_factor.side_effect = lambda _: original.copy()
            factor.validate_value.side_effect = lambda frame, *args, **kwargs: frame
            ledger = Mock()
            _publish_value(ledger, factor, 20240830, None, 0.004)
            ledger.publish.assert_called_once()
            published = ledger.publish.call_args.args[0]
            pd.testing.assert_frame_equal(original, unchanged)
            self.assertEqual(published[name].tolist(), [0.004, 9.])
            original.loc[0, name] = 0.004
            _publish_value(ledger, factor, 20240830, None, 0.004)
            ledger.publish.assert_called_once()
            original.loc[0, name] = 0.005
            with self.assertRaisesRegex(ValueError, 'changed after the replay audit'):
                _publish_value(ledger, factor, 20240830, None, 0.004)
            ledger.publish.assert_called_once()
