"""Validate GP public imports and logbook reuse across package moves."""
from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest import TestCase
from unittest.mock import patch

import joblib
import numpy as np

from src.res.experimental.gp import GeneticProgramming, gpGenerator, gpInput, main
from src.res.experimental.gp.util.recorder import gpRecorder
from src.res.experimental.gp.util.status import gpStatus
from src.res.experimental.gp.util.syntax import SyntaxRecord

__all__ = ['GeneticProgrammingTest']


class GeneticProgrammingTest(TestCase):
    def test_entry_points(self):
        for entry in (GeneticProgramming, gpGenerator, gpInput, main):
            self.assertTrue(entry.__module__.startswith('src.res.experimental.gp.'))

    def test_legacy_and_current_logbooks(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(gpRecorder, '_instance', None))
        recorder = gpRecorder(folder, gpStatus(1, 2))
        record = SyntaxRecord('test', metrics=np.array([0.15, np.nan]))
        old_name = 'src.res.gp.util.syntax'
        old_module = ModuleType(old_name)
        setattr(old_module, 'SyntaxRecord', SyntaxRecord)
        with patch.dict(sys.modules, {old_name: old_module}), patch.object(SyntaxRecord, '__module__', old_name):
            joblib.dump({'test': record}, recorder.path_historybook)
            recorder.dump_generation([record], [record], ['excluded'])
        original = recorder.path_historybook.read_bytes()
        self.assertIn(old_name.encode(), original)
        population, elite, forbidden = recorder.load_generation(i_gen=1)
        self.assertEqual(forbidden, ['excluded'])
        for saved in (population[0], elite[0], recorder.load_historybook()['test']):
            self.assertIs(type(saved), SyntaxRecord)
            np.testing.assert_array_equal(saved.metrics, record.metrics)
        self.assertEqual(original, recorder.path_historybook.read_bytes())
        recorder.dump_historybook({'test': record})
        self.assertIn(SyntaxRecord.__module__.encode(), recorder.path_historybook.read_bytes())
        self.assertEqual(recorder.load_historybook()['test'].syntax, 'test')
        self.assertNotIn(old_name, sys.modules)
