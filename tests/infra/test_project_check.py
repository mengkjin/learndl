"""Regression tests for the actual project quality checks."""

from __future__ import annotations

from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from runs import check_project


class ProjectQualityCheckTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(sys, 'path', sys.path.copy()))

    @unittest.skipUnless(shutil.which('node'), 'requires Node.js')
    def test_javascript_runtime_failure_is_reported(self):
        tests = self.root / 'tests'
        tests.mkdir()
        test = tests / 'probe.test.cjs'
        test.write_text("require('node:test').test('probe', () => {});")
        self.assertEqual(check_project.check_node_tests(self.root), 0)
        test.write_text("require('node:test').test('probe', () => { throw new Error('failed'); });")
        self.assertNotEqual(check_project.check_node_tests(self.root), 0)

    def test_discovery_rejects_a_silently_omitted_unittest_module(self):
        directory = self.root / 'check_fixture'
        hidden = directory / 'nested'
        hidden.mkdir(parents=True)
        (directory / '__init__.py').touch()
        body = 'import unittest\nclass Probe(unittest.TestCase):\n    def test_probe(self): pass\n'
        (directory / 'test_found.py').write_text(body)
        (hidden / 'test_missed.py').write_text(body)
        with patch.object(check_project.Logger, 'error') as error:
            self.assertEqual(check_project.check_test_discovery(directory), 1)
        error.assert_called_once_with('Unittest discovery omitted check_fixture/nested/test_missed.py')

    def test_proxy_cache_is_available_without_the_workbench(self):
        from src.proj.util.web.proxy.finder import ProxiesCache

        seen: list[str] = []

        def load(key: str) -> list[str]:
            seen.append(key)
            return [key]

        cached_load = ProxiesCache.cached_function(ttl_seconds=60)(load)
        self.assertEqual(cached_load('local'), ['local'])
        self.assertEqual(cached_load('local', use_cache=True), ['local'])
        self.assertEqual(seen, ['local'])

    def test_header_rejects_a_parameter_missing_from_the_callable(self):
        directory = self.root / 'scripts' / '1_data'
        directory.mkdir(parents=True)
        script = directory / '0_probe.py'
        header = "# description: Probe\n# parameters:\n#   count:\n#       type: int\n#       desc: Count\n\n"
        script.write_text(header + 'def main(count: int): pass\n')
        with patch.object(check_project.Logger, 'success'):
            self.assertEqual(check_project.check_script_headers(directory.parent), 0)
        script.write_text(header + 'def main(): pass\n')
        with patch.object(check_project.Logger, 'error') as error:
            self.assertEqual(check_project.check_script_headers(directory.parent), 1)
        error.assert_called_once_with("1_data/0_probe.py Parameters missing from main: ['count']")
        script.write_text(header + "@ScriptTool('probe')\ndef main(**kwargs): pass\n")
        with patch.object(check_project.Logger, 'error'):
            self.assertEqual(check_project.check_script_headers(directory.parent), 1)
        script.write_text("# description: [invalid\n\ndef main(): pass\n")
        with patch.object(check_project.Logger, 'error') as error:
            self.assertEqual(check_project.check_script_headers(directory.parent), 1)
        error.assert_called_once()
        self.assertIn('1_data/0_probe.py Invalid YAML header', error.call_args.args[0])

    def test_hidden_header_choices_are_checked_without_discovering_values(self):
        directory = self.root / 'scripts' / '4_train'
        directory.mkdir(parents=True)
        script = directory / '.probe.py'
        (directory / '.diagnostic.py').write_text('#!/usr/bin/env python\n\n"""No menu header."""\n')
        header = '# description: Probe\n# parameters:\n#   plan:\n#       type: str\n#       choices: {}\n#       desc: Plan\n\n'
        with patch('src.api.cli.script_choices.dynamic_choices') as choices:
            script.write_text(header.format('schedules'))
            self.assertEqual(check_project.check_script_headers(directory.parent), 0)
            for key in ('choices:', 'choices :', '"choices":'):
                script.write_text(header.replace('choices:', key).format('unknown'))
                with self.subTest(key=key), patch.object(check_project.Logger, 'error') as error:
                    self.assertEqual(check_project.check_script_headers(directory.parent), 1)
                    self.assertIn('4_train/.probe.py plan: Unknown choice source', error.call_args.args[0])
            choices.assert_not_called()

    @unittest.skipUnless(shutil.which('bash'), 'requires Bash')
    def test_broken_shell_syntax_fails_the_check(self):
        runs = self.root / 'runs'
        runs.mkdir()
        script = runs / 'probe.sh'
        script.write_text('if true; then :; fi\n')
        self.assertEqual(check_project.check_shell_scripts(self.root), 0)
        script.write_text('if true; then\n')
        self.assertNotEqual(check_project.check_shell_scripts(self.root), 0)
