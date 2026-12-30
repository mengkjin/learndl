"""Pipeline panes close only after explicit Quit, retaining the rerun menu."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import subprocess
import unittest
from unittest.mock import Mock, patch

from src.api.cli.script import RunPipelineScript
from src.api.interaction.ask import AskFor, AskFlag, LoopFlag
from src.ops.tasks.param_schema import ScriptParamSchema
from src.ops.tasks.script_header import ScriptParamInput
from src.ops.terminal.util.pausing import compose_with_done_action, EXPLICIT_QUIT_CODE

__all__ = ['PipelineQuitTest']


class PipelineQuitTest(unittest.TestCase):
    def test_fixed_pipeline_reopens_form_then_cancels(self):
        runner = SimpleNamespace(script_key='test', script=Path('/tmp/test.py'),
                                 format_path='test', header=SimpleNamespace(email=False))
        main = Mock(side_effect=[SystemExit(0), None])
        schema = ScriptParamSchema(runner.script, [ScriptParamInput('x', 'int', 'x')], {})
        with (patch('src.api.cli.script.iter_runnable_scripts', return_value=[runner]),
              patch('src.api.cli.script.ScriptRunner.from_key', return_value=runner),
              patch.object(RunPipelineScript, '_load_main', return_value=main),
              patch('src.shared.python_script.as_script_main', return_value=nullcontext()),
              patch('src.ops.scheduling.maintenance_gate.script_permit', return_value=nullcontext()),
              patch('src.ops.tasks.param_schema.ScriptParamSchema.from_source', return_value=schema),
              patch.object(AskFor, 'LoopTillExit', return_value=iter([LoopFlag(), LoopFlag(), LoopFlag()])),
              patch('src.api.cli.script_params.prompt_script_kwargs', side_effect=[
                  AskFlag('valid').set_result([{'x': 1}]), AskFlag('valid').set_result([{'x': 2}]),
                  AskFlag('exit')]) as params,
              patch.object(AskFor, 'Retry', side_effect=[
                  AskFlag('valid'), AskFlag('valid')]) as retry):
            with self.assertRaises(SystemExit) as error:
                RunPipelineScript(script_key='test', close_on_quit=True).run()
        self.assertEqual(error.exception.code, EXPLICIT_QUIT_CODE)
        self.assertEqual([c.kwargs for c in main.call_args_list], [{'x': 1}, {'x': 2}])
        self.assertEqual([call.kwargs['previous'] for call in params.call_args_list],
                         [None, {'x': 1}, {'x': 2}])
        self.assertEqual(retry.call_count, 2)

    def test_only_explicit_quit_skips_shell_pause(self):
        for code in (0, 1, EXPLICIT_QUIT_CODE):
            command = compose_with_done_action(f'(exit {code})', done_action='pause_unless_quit')
            result = subprocess.run(['bash', '-c', command], input='x', text=True, capture_output=True)
            self.assertEqual('Press any key' in result.stdout, code != EXPLICIT_QUIT_CODE)
        command = compose_with_done_action('(exit 0)')
        self.assertIn('Press any key', command)

    def test_manual_quit_keeps_normal_exit_status(self):
        with self.assertRaises(SystemExit) as error:
            RunPipelineScript()._handle_quit('Quit selected')
        self.assertEqual(error.exception.code, 0)

    def test_pause_on_error_preserves_exit_status_and_displays_failure(self):
        for code in (0, 7, 255):
            with self.subTest(code=code):
                command = compose_with_done_action(f'(exit {code})', done_action='pause_on_error')
                result = subprocess.run(['bash', '-c', command], input='\n', text=True, capture_output=True)
                self.assertEqual(result.returncode, code)
                self.assertEqual('Press Enter to close' in result.stdout, code != 0)
                if code:
                    self.assertIn(f'exit {code}', result.stdout)
