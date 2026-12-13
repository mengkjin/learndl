"""Protect production routes and the common CLI and Streamlit pipeline catalog."""
from __future__ import annotations

from contextlib import nullcontext
import json
import os
import runpy
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.automation.launcher import launch_command
from src.shared.project_root import execute_in_checkout, find_project_root

ROOT = Path(__file__).resolve().parents[2]


class CheckoutLauncherTest(unittest.TestCase):
    def test_production_routes_keep_the_same_dispatch(self):
        runner = ['-m', 'src.automation.scheduling.runner', 'legacy']
        entries = {
            'daily': [*runner, 'daily_update'],
            'weekly': [*runner, 'weekly_update'],
            'rcquant': [*runner, 'rcquant_sec_backfill'],
            'install-schedules': ['-m', 'src.automation.scheduling.installer'],
        }
        for name, argv in entries.items():
            with self.subTest(name=name):
                self.assertEqual(launch_command(ROOT, name, ['--with-spaces', 'two words'])[1:],
                                 [*argv, '--with-spaces', 'two words'])

    def test_windows_launcher_passes_filename_arguments_and_returns_status(self):
        command = [r'C:\Python environment\python.exe', 'compare.py', 'first report.xlsx', 'second report.xlsx']
        with patch('src.shared.project_root.sys.platform', 'win32'), patch(
            'src.shared.project_root.subprocess.run', return_value=SimpleNamespace(returncode=7),
        ) as execute:
            self.assertEqual(execute_in_checkout(ROOT, command), 7)
        execute.assert_called_once_with(command, cwd=ROOT)

    @unittest.skipUnless(os.name == 'posix' and shutil.which('bash'), 'requires bash')
    def test_shell_anchors_to_the_selected_checkout_from_another_worktree(self):
        with TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            checkout = base / 'selected checkout'
            other = base / 'other checkout'
            for root in (checkout, other):
                (root / 'src').mkdir(parents=True)
                (root / 'pyproject.toml').touch()
                self.assertEqual(find_project_root(root / 'src'), root)
            runs = checkout / 'runs'
            runs.mkdir()
            wrappers = {'daily_update.sh': 'daily', 'weekly_update.sh': 'weekly',
                        'rcquant_sec_backfill.sh': 'rcquant', 'install_schedules.sh': 'install-schedules',
                        'launch.sh': 'streamlit'}
            for name in ('_launcher.sh', *wrappers):
                shutil.copy2(ROOT / 'runs' / name, runs)
            executable = checkout / '.venv' / 'bin' / 'python'
            executable.parent.mkdir(parents=True)
            executable.write_text('#!/bin/sh\npwd -P\nprintf "%s\\n" "$@"\n')
            executable.chmod(0o700)
            env = {name: value for name, value in os.environ.items() if name != 'LEARNDL_PYTHON'}
            for name, entry in wrappers.items():
                with self.subTest(wrapper=name):
                    result = subprocess.run(['bash', str(runs / name), '--data', 'input file'],
                                            cwd=other, capture_output=True, text=True, env=env, timeout=20)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.splitlines(),
                                     [str(checkout), '-m', 'src.automation.launcher', entry, '--data', 'input file'])

    def test_cli_dispatches_with_canonical_class_identity_for_reload(self):
        from src.api.calls.launcher import DirectCallHub
        from src.proj.util.cli.session import build_exec_argv

        command = launch_command(ROOT, 'cli')
        self.assertEqual(command[1:], ['-m', 'src.api.calls'])
        with patch.object(DirectCallHub, 'go') as go:
            runpy.run_module(command[-1], run_name='__main__')
        go.assert_called_once_with()
        executable, option, body = build_exec_argv(DirectCallHub, {})
        self.assertEqual([executable, option], [command[0], '-c'])
        self.assertIn('from src.api.calls.launcher import DirectCallHub', body)

    def test_compare_models_is_standalone_and_preserves_argparse(self):
        from src.api.calls.launcher import DirectCallHub
        from src.api.interactive.ui import page
        from src.tasks.script import PathItem, iter_runnable_scripts

        items = PathItem.iter_folder()
        keys = [runner.script_key for runner in iter_runnable_scripts(items)]
        self.assertTrue(keys)
        self.assertNotIn('5_test/3_compare_models.py', keys)
        self.assertEqual(keys, [runner.script_key for _, runner, _ in DirectCallHub._pipeline_script_entries()])
        with patch.object(page, 'SC', SimpleNamespace(path_items=items)), \
             patch.object(page, '_get_script_page', side_effect=lambda key: {'key': key}):
            self.assertEqual(keys, list(page.script_pages()))
        result = subprocess.run([sys.executable, '-m', 'src.automation.launcher', 'compare-models', '--help'],
                                cwd=ROOT, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--specs', result.stdout)
        self.assertIn('--output-dir', result.stdout)

    def test_blacklisted_historical_script_remains_registered_in_streamlit(self):
        from src.api.interactive.ui import navigation, page
        from src.proj import MACHINE

        script_key = '1_autorun/2_weekly_update.py'
        intro = {'page': object()}
        with patch.object(MACHINE, 'name', 'Mathews-Mac'), patch.object(
            page.st, 'session_state', {},
        ), patch.object(page.st, 'Page', side_effect=lambda _, **args: SimpleNamespace(**args)):
            self.assertNotIn(script_key, page.script_pages())
            report = page.get_page(script_key)['page']
            self.assertEqual(report.visibility, 'hidden')
            with patch.object(navigation, 'SC', SimpleNamespace(intro_pages={'home': intro})), \
                 patch.object(navigation.st, 'navigation') as navigate, patch.object(navigation.st, 'html'):
                navigation.top_navigation()
            groups = navigate.call_args.kwargs['pages']
            self.assertTrue(any(target is report for group in groups.values() for target in group))

    def test_streamlit_restores_saved_parameters_from_both_shell_formats(self):
        from src.api.interactive.widgets import ParamInputsForm

        key = '1_autorun/3_rollback_update.py'
        form = ParamInputsForm(key, [])
        arguments = {'source_bundle': "/source checkout/rollback; source's input=1.feather",
                     'mode': '--safe "settings"', 'dry_run': True}
        command = shlex.join(['python', '-m', 'src.shared.python_script',
                              f'/selected checkout/scripts/{key}', '--source_bundle', str(arguments['source_bundle']),
                              f"--mode={arguments['mode']}", '--dry_run', 'True'])
        self.assertEqual(form.cmd_to_param_values(command), arguments)

        source_bundle = 'C:\\backup data\\'
        windows_argv = [r'C:\Python environment\python.exe', '-m', 'src.shared.python_script',
                        r'C:\selected checkout\scripts\1_autorun\3_rollback_update.py',
                        '--source_bundle', source_bundle, '--mode=--safe "settings"', '--dry_run', 'True']
        windows = subprocess.list2cmdline(windows_argv)
        self.assertEqual(form.cmd_to_param_values(windows), {
            'source_bundle': source_bundle, 'mode': '--safe "settings"', 'dry_run': True,
        })
        legacy = f'uv run --frozen {ROOT}/scripts/{key} --dry_run True --cutoff 20240101'
        self.assertEqual(form.cmd_to_param_values(legacy), {'dry_run': True, 'cutoff': '20240101'})

    @unittest.skipUnless(os.name == 'posix', 'requires descriptor passing')
    def test_legacy_scheduled_child_imports_the_selected_checkout(self):
        from src.automation.scheduling import runner
        from src.proj import PATH

        with TemporaryDirectory() as directory:
            checkout = Path(directory).resolve() / 'selected checkout'
            scripts = checkout / 'scripts'
            scripts.mkdir(parents=True)
            (checkout / 'phase4_checkout_probe.py').write_text('VALUE = "selected"\n')
            source = scripts / 'daily fixture.py'
            source.write_text('from phase4_checkout_probe import VALUE\nassert VALUE == "selected"\n')
            with patch.object(PATH, 'main', checkout), patch.object(runner, 'installed_config', return_value=None), \
                 patch.object(runner, 'resolve_entrypoint', return_value=source), \
                 patch.object(runner.version_patch, 'business_lease', return_value=nullcontext(2)), \
                 patch('src.automation.scheduling.maintenance_gate.permit', return_value=nullcontext()), \
                 patch('src.automation.scheduling.maintenance_gate.pass_fds', return_value=()):
                self.assertEqual(runner.legacy('daily_update', []), 0)

    def test_windows_pipeline_has_a_direct_argv_for_detached_launches(self):
        from src.proj.util.script import ScriptCmd
        from src.proj.util.shell import Shell

        source_bundle = 'C:\\backup data\\'
        command = ScriptCmd(ROOT / 'scripts' / '1_autorun' / '3_rollback_update.py',
                            {'source_bundle': source_bundle, 'task_id': 'fixture-1'}, mode='os')
        with patch('src.proj.util.shell.util.commands.sys.platform', 'win32'), patch.object(Shell, 'run') as run:
            line = str(command)
            expected = subprocess.list2cmdline([source_bundle])
            self.assertIn(f'--source_bundle {expected} --task_id fixture-1', line)
            command.run()
        self.assertEqual(run.call_args.args[0][-4:], ['--source_bundle', source_bundle, '--task_id', 'fixture-1'])
        self.assertEqual(run.call_args.kwargs['cwd'], ROOT)

    @unittest.skipUnless(os.name == 'posix', 'requires POSIX shell argument rules')
    def test_pipeline_subprocess_preserves_paths_and_task_parameters(self):
        from src.proj.util.script import ScriptCmd

        with TemporaryDirectory() as directory:
            source = Path(directory).resolve() / "script with spaces.py"
            capture = source.with_suffix('.json')
            source.write_text(
                'from pathlib import Path\nimport json\n'
                'from src.proj.util.shell.util.argparse import argparse_dict\n'
                'Path(__file__).with_suffix(".json").write_text(json.dumps(argparse_dict()))\n',
            )
            parameters = {'source_bundle': str(source), 'task_id': 'fixture-1', 'source': 'cli',
                          'special': '--a quoted "value"'}
            command = ScriptCmd(source, parameters, mode='os')
            result = subprocess.run(shlex.split(str(command)), cwd=ROOT, capture_output=True,
                                    text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(capture.read_text()), parameters)
