"""Run project tests, JavaScript syntax checks, Ruff, Pyright and module declarations."""
from __future__ import annotations

import argparse
import subprocess
import sys

from src.api.calls.source_code import CheckCodeIssues
from src.proj import Logger, PATH

__all__ = ['main']


def check_javascript() -> int:
    result = 0
    count = 0
    for directory in (PATH.srcs, PATH.main / 'tests'):
        for path in sorted(directory.rglob('*')):
            if path.suffix not in ('.js', '.mjs') or not path.is_file():
                continue
            count += 1
            with path.open('rb') as source:
                status = subprocess.run(['node', '--check', '--input-type=module'], stdin=source).returncode
            if status:
                Logger.error(f'JavaScript syntax check failed for {path.relative_to(PATH.main)}')
                result = status
    if not result:
        Logger.success(f'Checked {count} JavaScript files with Node')
    return result


def check_declarations() -> int:
    checks = (
        CheckCodeIssues._check_module_docstring_existence,
        CheckCodeIssues._check_future_annotations_existence,
        CheckCodeIssues._check___all___existence,
    )
    errors = 0
    for path in sorted(PATH.srcs.rglob('*.py')):
        for check in checks:
            if not check(path):
                Logger.error(f'{path.relative_to(PATH.main)}: {check.__doc__}')
                errors += 1
    if not errors:
        Logger.success('Python module declarations passed')
    return int(bool(errors))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tests', nargs='+', metavar='MODULE', help='Select unittest modules or test cases.')
    options = parser.parse_args(argv)
    python = sys.executable
    requested = options.tests or ['discover', '-s', 'tests', '-t', '.']
    commands = (
        [python, '-m', 'unittest', *requested],
        [python, '-m', 'ruff', 'check', 'src', 'scripts'],
        [python, '-m', 'pyright', '--pythonpath', python, 'src', 'scripts'],
    )
    results = []
    for command in commands:
        try:
            results.append(subprocess.run(command, cwd=PATH.main).returncode)
        except FileNotFoundError as error:
            Logger.error(str(error))
            results.append(1)
    try:
        results.append(check_javascript())
    except FileNotFoundError as error:
        Logger.error(str(error))
        results.append(1)
    results.append(check_declarations())
    return int(any(results))


if __name__ == '__main__':
    sys.exit(main())
