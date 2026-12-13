"""Exercise the Project Console comparison against saved model reports and logs."""
from __future__ import annotations

import importlib
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.api.learndl_monitor.compare_view import ComparisonShelf, training_summary
from src.res.model.analytic.compare import CompareConfig, compare_models

__all__ = []


class CompareAppTest(unittest.TestCase):
    def test_partial_top_and_disjoint_windows(self):
        fixture = importlib.import_module('tests.models.test_model_compare').CompareInputTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        third = fixture.root / 'c.xlsx'
        pd.read_excel(fixture.paths[0], sheet_name='factor@ic_curve').to_excel(
            third, sheet_name='factor@ic_curve', index=False,
        )
        config = CompareConfig(trade_dates=tuple(fixture.dates))
        sources = [*fixture.paths, third]
        result = compare_models(sources, config=config, allow_partial=True, export=False,
                                display=False, generate_figures=False)
        self.assertEqual(result.metadata['ic_window']['n_models'], 3)
        self.assertEqual(result.metadata['top_window']['n_models'], 2)
        self.assertTrue(pd.isna(result.summary.iloc[2]['top_pf_annualized']))
        self.assertTrue(pd.notna(result.summary.iloc[0]['top_pf_annualized']))
        self.assertIn('Missing t50', ' '.join(result.diagnostics.reason))
        with self.assertRaisesRegex(ValueError, 'Missing t50'):
            compare_models(sources, config=config, export=False, generate_figures=False, display=False)
        config.start = 20250101
        empty = compare_models(sources, config=config, allow_partial=True, export=False,
                               display=False, generate_figures=False)
        self.assertNotIn('ic_window', empty.metadata)
        self.assertTrue(empty.diagnostics.reason.str.contains('No common dates').any())

    def test_training_latest_summary_per_date_and_replica(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'train.md'
            html = Path(temp) / 'legacy.html'
            html.write_text('<p>m #0 @20240102|Trial0-0 ModelEpoch#1|BestAttempt Trial0-0'
                            '|best Trial0-0 [Ph0 Ep0] xxx|Cost 1.0Min</p>')
            path.write_text(
                '- m #0 @20240102|Trial0-0 ModelEpoch#5|BestAttempt Trial0-0'
                '|best Trial0-0 [Ph0 Ep1] xxx|Cost 4.0Min, 4.0Sec/Ep\n'
                '- m #1 @20240102|Trial1-0 ModelEpoch#7|BestAttempt Trial0-0'
                '|best Trial0-0 [Ph0 Ep0,Ph0 Ep3] xxx|Cost 6.0Min, 6.0Sec/Ep\n'
                '- m #0 @20240102 · Ph0 Ep900 (an unfinished run)\n'
            )
            self.assertEqual(training_summary(path, (html,)), {
                'epochs': {'mean': 6.0, 'n': 2},
                'best_epoch': {'mean': 2.0, 'n': 1},
                'minutes': {'mean': 5.0, 'n': 2},
            })
            self.assertEqual(training_summary(None, ()), {})

    def test_guest_cannot_choose_paths(self):
        with self.assertRaises(PermissionError):
            ComparisonShelf(None).sources({'extra': ['/tmp/portable.xlsx']}, guest=True)
