"""Verify script parameter editing and the lifetime of submission defaults."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.api.interaction.ask import AskFlag, AskFor, LoopFlag
from src.api.cli.launcher import DirectCallHub
from src.api.cli.script import RunPipelineScript
from src.api.cli import script_params
from src.ops.tasks.param_schema import ScriptParamSchema
from src.ops.tasks.script_header import ScriptParamInput

__all__ = []


def chose(value: str) -> AskFlag[str]:
    return AskFlag('valid').set_result([value])


class ParameterFormTest(unittest.TestCase):
    def test_preview_is_copyable_and_cancel_never_submits(self):
        schema = ScriptParamSchema(Path('pipeline with spaces.py'), [
            ScriptParamInput('count', 'int', 'Count', default=11, min=2, max=9),
            ScriptParamInput('key', 'str', 'Key', sensitive=True),
        ], {})
        with (
            patch.object(AskFor, 'check_interactive', return_value=True),
            patch.object(AskFor, 'Options', side_effect=[
                AskFlag('invalid'),
                chose('Run script'), chose('Preview command'), AskFlag('exit'),
            ]),
            patch.object(script_params.Logger, 'stdout') as stdout,
            patch.object(script_params.Logger, 'warning') as warning,
        ):
            outcome = script_params.prompt_script_kwargs(schema, preset={'key': 'private-value'})
        self.assertTrue(outcome.exit)
        displayed = '\n'.join(str(call.args[0]) for call in stdout.call_args_list)
        self.assertIn('pipeline with spaces.py', displayed)
        self.assertIn('--count=11', displayed)
        self.assertIn('<redacted>', displayed)
        self.assertNotIn('private-value', displayed)
        warning.assert_called_once()

    def test_preview_preserves_literal_text_and_skips_standalone_parsers(self):
        import shlex
        import sys

        from src.api.cli.model_compare import comparison_schema
        from src.ops.tasks.recorder import BackendTaskRecorder

        schema = ScriptParamSchema(Path('pipeline.py'), [], {})
        values = {'text': '123', 'flag': 'True', 'blank': '', 'path': 'some path', 'number': 2}
        with (patch.object(script_params.Logger, 'stdout') as stdout, patch.object(sys, 'platform', 'darwin')):
            script_params._preview(schema, values)
            argv = shlex.split(stdout.call_args.args[0])
        with patch.object(sys, 'argv', argv[3:]):
            parsed = BackendTaskRecorder.parse_kwargs({})
        self.assertEqual(parsed, values | {'source': 'py'})

        with (patch.object(AskFor, 'check_interactive', return_value=True),
              patch.object(AskFor, 'Options', return_value=AskFlag('exit')) as select,
              patch.object(script_params.Logger, 'stdout')):
            script_params.prompt_script_kwargs(comparison_schema())
        self.assertNotIn('Preview command', select.call_args.args[0])

    def test_dynamic_declarations_resolve_through_the_same_live_source(self):
        from src.proj.util.script.param_codec import default_value

        for source in ('modules', 'schedules', 'linear_schedules', 'models', 'factors',
                       'trackingports', 'backtestports'):
            with self.subTest(source=source):
                old = ScriptParamInput('choice', f'Options.available_{source}()', 'Choice',
                                       default='prefix/value', prefix='prefix/')
                new = ScriptParamInput('choice', 'str', 'Choice',
                                       default='prefix/value', prefix='prefix/', choices=old.choices)
                self.assertEqual(old, new)
                self.assertEqual(old.choices, source)
                with patch.object(script_params, 'dynamic_choices', return_value=['second', 'value']) as resolve:
                    self.assertEqual(default_value(old), 'value')
                    resolve.assert_not_called()
                    for parameter in (old, new):
                        self.assertEqual(script_params._current_choices(parameter), ['second', 'value'])
                    self.assertEqual([call.args[0] for call in resolve.call_args_list], [source, source])
        for invalid in ('Options.available_models(1)', 'Options.available_unknown()', 'str(1)'):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'choice:'):
                ScriptParamInput('choice', invalid, 'Choice')
        with self.assertRaisesRegex(ValueError, 'one dynamic choice'):
            ScriptParamInput('choice', 'Options.available_models()', 'Choice', choices='factors')

    def test_failed_refresh_rejects_both_header_syntaxes(self):
        for param in (
            ScriptParamInput('model', 'Options.available_models()', 'Model', required=True),
            ScriptParamInput('model', 'str', 'Model', required=True, choices='models'),
        ):
            with self.subTest(type=param.type):
                schema = ScriptParamSchema(Path('pipeline.py'), [param], {})
                with (patch.object(script_params, 'dynamic_choices', side_effect=OSError('offline')),
                      patch.object(script_params.Logger, 'warning')):
                    self.assertIn('cannot refresh', script_params._invalid_value(schema, param, 'old') or '')
                    self.assertFalse(script_params._prompt_value(schema, param, 'old').valid)

    def test_stage_cannot_be_cleared_and_secrets_are_masked(self):
        from src.proj import PATH

        schema = ScriptParamSchema.from_source(PATH.scpt / '4_train' / '2_schedule_model.py')
        assert schema is not None
        stage = next(param for param in schema.params if param.name == 'stage')
        key = ScriptParamInput('key', 'str', 'Key', sensitive=True)
        with patch.object(AskFor, 'Options', return_value=chose('0')) as pick:
            script_params._prompt_value(schema, stage, 0)
            self.assertEqual(pick.call_args.args[0], [0, 1, 2])
        self.assertIsNotNone(script_params._invalid_value(schema, stage, None))
        with (patch.object(AskFor, 'check_interactive', return_value=True),
              patch('src.api.interaction.ask.questionary.password') as password,
              patch('src.api.interaction.ask.prompt_text') as plain):
            password.return_value.ask.return_value = 'private'
            self.assertEqual(script_params._prompt_value(schema, key, None).result, 'private')
            plain.assert_not_called()

    def test_dynamic_value_rejected_on_submission_and_reselected(self):
        schema = ScriptParamSchema(Path('pipeline.py'), [
            ScriptParamInput('schedule', 'Options.available_schedules()', 'Schedule', required=True),
        ], {})
        with (
            patch.object(AskFor, 'check_interactive', return_value=True),
            patch.object(AskFor, 'Options', side_effect=[
                chose('Reuse last submission in this session'), chose('Run script'),
                chose('Edit schedule'), chose('new'), chose('Run script'),
            ]),
            patch.object(script_params, 'dynamic_choices', return_value=['new']) as resolve,
            patch.object(script_params.Logger, 'stdout'),
            patch.object(script_params.Logger, 'warning') as warning,
        ):
            outcome = script_params.prompt_script_kwargs(schema, previous={'schedule': 'old'})
        self.assertEqual(outcome.result, {'schedule': 'new'})
        self.assertTrue(any('Select a new value' in call.args[0] for call in warning.call_args_list))
        self.assertTrue(all(call.args == ('schedules',) for call in resolve.call_args_list))

    def test_explicit_reuse_and_reset_leave_run_identity_and_credentials_at_current_defaults(self):
        schema = ScriptParamSchema(Path('pipeline.py'), [
            ScriptParamInput('count', 'int', 'Count', default=3),
            ScriptParamInput('run_id', 'str', 'Run ID', default='new-run'),
            ScriptParamInput('password', 'str', 'Password'),
        ], {})
        previous = {'count': 7, 'run_id': 'old-run', 'password': 'stored-secret'}
        self.assertEqual(script_params.reusable_script_kwargs(schema, previous), {'count': 7})
        for actions, expected in (
            (['Run script'], 3),
            (['Reuse last submission in this session', 'Run script'], 7),
            (['Reuse last submission in this session', 'Restore current defaults', 'Run script'], 3),
        ):
            with (
                self.subTest(actions=actions),
                patch.object(AskFor, 'check_interactive', return_value=True),
                patch.object(AskFor, 'Options', side_effect=[chose(action) for action in actions]),
                patch.object(script_params.Logger, 'stdout'),
            ):
                outcome = script_params.prompt_script_kwargs(schema, previous=previous)
            self.assertEqual(outcome.result, {'count': expected, 'run_id': 'new-run', 'password': None})


class PipelineSessionTest(unittest.TestCase):
    def test_hub_starts_one_pipeline_pane_for_the_session(self):
        with patch.object(RunPipelineScript, 'spawn_in_pane') as start:
            DirectCallHub()._dispatch_top_level('Run Pipeline Script')
        start.assert_called_once_with(close_on_quit=True, done_action='pause_unless_quit')

    def test_returning_to_a_script_in_the_same_pane_offers_its_values(self):
        def runner(key: str):
            return SimpleNamespace(script_key=key, format_path=key, desc=key,
                                   script=Path(f'{key}.py'), header=SimpleNamespace(email=False))

        schema = ScriptParamSchema(Path('pipeline.py'), [ScriptParamInput('count', 'int', 'Count')], {})
        runners = [runner('a'), runner('b')]
        forms = [
            AskFlag('valid').set_result([{'count': 7}]),
            AskFlag('valid').set_result([{'count': 9}]),
            AskFlag('exit'),
            AskFlag('exit'),
        ]
        main = Mock()
        with (
            patch('src.api.cli.script.iter_runnable_scripts', return_value=runners),
            patch('src.shared.python_script.as_script_main', return_value=nullcontext()),
            patch('src.ops.scheduling.maintenance_gate.script_permit', return_value=nullcontext()),
            patch('src.ops.scheduling.data_maintenance.priority_scope', return_value=nullcontext()),
            patch.object(ScriptParamSchema, 'from_source', return_value=schema),
            patch.object(RunPipelineScript, '_load_main', return_value=main) as load_main,
            patch.object(AskFor, 'LoopTillExit', side_effect=[
                iter([LoopFlag() for _ in range(3)]), iter([LoopFlag()]),
            ]),
            patch.object(AskFor, 'Options', side_effect=[chose(key) for key in ('a', 'b', 'a', 'a')]),
            patch('src.api.cli.script_params.prompt_script_kwargs', side_effect=forms) as collect,
            patch.object(AskFor, 'Retry', return_value=AskFlag('valid')),
        ):
            RunPipelineScript().run()
            RunPipelineScript().run()
        self.assertEqual([call.kwargs.get('previous') for call in collect.call_args_list],
                         [None, None, {'count': 7}, None])
        self.assertEqual([call.kwargs for call in main.call_args_list], [{'count': 7}, {'count': 9}])
        self.assertEqual(load_main.call_count, 2)
