"""Check that checkout discovery works without an installed machine configuration."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from src.shared.project_root import find_project_root


class ProjectRootTest(unittest.TestCase):
    def test_selects_the_anchor_checkout_when_paths_contain_spaces(self) -> None:
        with TemporaryDirectory() as directory:
            parent = Path(directory).resolve()
            for worktree in ('production checkout', 'linked worktree'):
                root = parent / worktree
                src = root / 'src'
                src.mkdir(parents=True)
                (root / 'pyproject.toml').touch()
                nested = src / 'nested'
                nested.mkdir()
                (nested / 'pyproject.toml').touch()
                anchor = nested / 'entry.py'
                anchor.touch()
                self.assertEqual(find_project_root(anchor), root)
                self.assertEqual(find_project_root(nested), root)
                self.assertFalse((root / '.secret').exists())

    def test_machine_and_automation_use_the_current_checkout(self) -> None:
        from src.automation.paths import project_root
        from src.proj.env.machine import get_project_root

        expected = Path(__file__).resolve().parents[2]
        self.assertEqual(project_root(), expected)
        self.assertEqual(get_project_root(), expected)

    def test_missing_checkout_has_no_machine_or_directory_side_effects(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            code = """import sys
from pathlib import Path
from src.shared.project_root import find_project_root

directory = Path(sys.argv[1])
try:
    find_project_root(directory)
except RuntimeError as error:
    assert str(directory) in str(error)
else:
    raise AssertionError('Expected checkout discovery to fail')
assert not any(directory.iterdir())
assert 'src.proj' not in sys.modules
"""
            subprocess.run([sys.executable, '-c', code, str(root)], check=True, timeout=30)


if __name__ == '__main__':
    unittest.main()
