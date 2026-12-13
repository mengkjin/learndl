"""Regression coverage for the project source declaration checks."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.api.calls import source_code


class DeclarationChecksTest(unittest.TestCase):
    def test_only_numeric_exports_are_exempt_in_both_path_forms(self):
        checks = source_code.CheckCodeIssues
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with patch.object(source_code, 'PATH', SimpleNamespace(main=root)):
                for package, exempt in [('numeric/nested', True), ('numeric_extra', False)]:
                    module = root / 'src/shared' / package / 'example.py'
                    module.parent.mkdir(parents=True)
                    module.write_text('value = 1\n')
                    for path in (module, Path(os.path.relpath(module))):
                        with self.subTest(path=path):
                            self.assertEqual(checks._check___all___existence(path), exempt)
                            self.assertFalse(checks._check_future_annotations_existence(path))
                            self.assertFalse(checks._check_module_docstring_existence(path))
