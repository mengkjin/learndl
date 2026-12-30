"""Run the Python and Node suites, script checks, Ruff, Pyright and module declarations."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

from src.api.cli.source_code import CheckCodeIssues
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


def _run(command: list[str], *, cwd: Path) -> int:
    try:
        return subprocess.run(command, cwd=cwd).returncode
    except FileNotFoundError as error:
        Logger.error(str(error))
        return 1


def check_node_tests(root: Path) -> int:
    files = sorted((root / 'tests').rglob('*.test.cjs'))
    if not files:
        Logger.error('No Node test files found under tests')
        return 1
    return _run(['node', '--test', *(str(path.relative_to(root)) for path in files)], cwd=root)


def _test_cases(suite: unittest.TestSuite) -> Iterator[unittest.TestCase]:
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _test_cases(item)
        elif isinstance(item, unittest.TestCase):
            yield item


def check_test_discovery(directory: Path) -> int:
    """Detect runnable Python test modules omitted by the default discovery."""
    loader = unittest.TestLoader()
    cases = list(_test_cases(loader.discover(str(directory), top_level_dir=str(directory.parent))))
    names = Counter(case.id() for case in cases)
    modules = {type(case).__module__ for case in cases}
    issues = [f'Duplicate test ID {name}' for name, count in names.items() if count > 1]
    if not cases:
        issues.append(f'No unittest cases were collected from {directory}')
    for path in sorted(directory.rglob('test_*.py')):
        module = '.'.join(path.relative_to(directory.parent).with_suffix('').parts)
        if module not in modules and loader.loadTestsFromName(module).countTestCases():
            issues.append(f'Unittest discovery omitted {path.relative_to(directory.parent).as_posix()}')
    issues.extend(str(error) for error in loader.errors)
    if issues:
        for issue in issues:
            Logger.error(issue)
        return 1
    Logger.success(f'Unittest collected {len(cases)} cases from {len(modules)} modules')
    return 0


def check_script_headers(root: Path) -> int:
    from src.ops.tasks.script import PathItem
    from src.ops.tasks.script_header import ScriptHeader

    failed = 0
    count = 0
    for item in PathItem.iter_folder(root, max_level=2):
        relative = item.path.relative_to(root)
        if item.level == 0 or not item.is_file or not relative.parts[0][:1].isdigit():
            continue
        count += 1
        try:
            header = ScriptHeader.read_from_file(item.path, strict=True)
            tree = ast.parse(item.path.read_text(encoding='utf-8'), filename=str(item.path))
            parameters = header.get_param_inputs()
            if any(not isinstance(param.name, str) or not param.name.isidentifier() for param in parameters):
                raise ValueError('Parameter names must be Python identifiers')
            if header.entrypoint == 'pipeline':
                main = next(
                    (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main'), None,
                )
                if main is None:
                    raise ValueError('Pipeline scripts need a main function')
                script_tool = any(
                    isinstance(node, ast.Call) and (
                        isinstance(node.func, ast.Name) and node.func.id == 'ScriptTool'
                        or isinstance(node.func, ast.Attribute) and node.func.attr == 'ScriptTool'
                    ) for node in main.decorator_list
                )
                if script_tool or main.args.kwarg is None:
                    names = {arg.arg for arg in (*main.args.args, *main.args.kwonlyargs)}
                    unmatched = {param.name for param in parameters} - names
                    if unmatched:
                        raise ValueError(f'Parameters missing from main: {sorted(unmatched)}')
        except (SyntaxError, OSError, ValueError, TypeError, AssertionError) as error:
            failed = 1
            Logger.error(f'{relative.as_posix()} {error}')
    for path in sorted(root.glob('[0-9]*/.*.py')):
        # Standalone diagnostics can omit the YAML block. Validate declared headers
        # using the same parser as the menu, without evaluating any providers.
        try:
            ScriptHeader.read_from_file(path, strict=True, allow_empty=True).get_param_inputs()
        except (OSError, ValueError, TypeError, AssertionError) as error:
            failed = 1
            Logger.error(f'{path.relative_to(root).as_posix()} {error}')
    if not failed:
        Logger.success(f'Checked {count} numbered script headers')
    return failed


def check_shell_scripts(root: Path) -> int:
    bash = shutil.which('bash')
    if bash is None:
        Logger.note('Skipped shell syntax checks because Bash is unavailable')
        return 0
    files = sorted((root / 'runs').rglob('*.sh'))
    results = [_run([bash, '-n', str(path.relative_to(root))], cwd=root) for path in files]
    return int(any(results))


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
    if not options.tests:
        results.append(check_test_discovery(PATH.main / 'tests'))
    results.extend(_run(command, cwd=PATH.main) for command in commands)
    try:
        results.append(check_javascript())
    except FileNotFoundError as error:
        Logger.error(str(error))
        results.append(1)
    results.extend((
        check_node_tests(PATH.main),
        check_script_headers(PATH.scpt),
        check_shell_scripts(PATH.main),
        check_declarations(),
    ))
    return int(any(results))


if __name__ == '__main__':
    sys.exit(main())
