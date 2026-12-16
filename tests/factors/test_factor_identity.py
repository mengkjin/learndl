"""Check factor name conflicts and repeated imports in the real calculator registry."""

from __future__ import annotations

from importlib import import_module, invalidate_caches, reload
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.proj import PATH
from src.res.factor.calculator.factor_calc import FactorCalculator


_NAME = 'fixture_factor_identity'
_SOURCE = """from src.res.factor.calculator.factor_calc import ValueFactor

class fixture_factor_identity(ValueFactor):
    init_date = 20260101
    description = 'test factor identity'

    def calc_factor(self, date):
        return None
"""


class FactorIdentityTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(sys, 'path', [str(self.root), *sys.path]))
        self.addCleanup(FactorCalculator.registry.pop, _NAME, None)
        for name in ('factor_identity_left', 'factor_identity_right'):
            self.addCleanup(sys.modules.pop, name, None)

    def load(self, module: str, source: str):
        (self.root / (module + '.py')).write_text(source)
        invalidate_caches()
        return import_module(module)

    def test_different_modules_cannot_register_the_same_name(self):
        left = self.load('factor_identity_left', _SOURCE)
        factor = left.fixture_factor_identity
        with self.assertRaisesRegex(ValueError, r'factor_identity_left.*factor_identity_right'):
            self.load('factor_identity_right', _SOURCE)
        self.assertIs(FactorCalculator.registry[_NAME], factor)

    def test_two_definitions_in_one_file_report_both_sites(self):
        second_line = len(_SOURCE.splitlines()) + 3
        with self.assertRaisesRegex(
            ValueError, rf'factor_identity_left[.]py:3.*factor_identity_left[.]py:{second_line}',
        ):
            self.load('factor_identity_left', _SOURCE + _SOURCE)
        self.assertIn(_NAME, FactorCalculator.registry)

    def test_normal_reload_keeps_the_name_and_database_key(self):
        module = self.load('factor_identity_left', _SOURCE)
        original = module.fixture_factor_identity
        self.assertIs(import_module(module.__name__).fixture_factor_identity, original)
        new = reload(module).fixture_factor_identity
        self.assertIsNot(original, new)
        self.assertIs(FactorCalculator.registry[_NAME], new)
        self.assertEqual((new.factor_name, new.db_src, new.db_key), (_NAME, 'stock_factor', _NAME))
        filename = module.__file__
        assert filename is not None
        with self.assertRaisesRegex(ValueError, 'already defined'):
            exec(compile(_SOURCE, filename, 'exec'), vars(module))
        self.assertIs(FactorCalculator.registry[_NAME], new)

    def test_optimized_python_still_rejects_duplicate_definitions(self):
        name = f'{type(self).__module__}.{type(self).__name__}.test_two_definitions_in_one_file_report_both_sites'
        result = subprocess.run(
            [sys.executable, '-O', '-m', 'unittest', name],
            cwd=PATH.main, capture_output=True, text=True, timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
