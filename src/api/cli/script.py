"""Direct calls for running pipeline scripts."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.ops.tasks.database import TaskSubmissionConflict
from src.ops.tasks.script import ScriptRunner, iter_runnable_scripts
from src.api.cli.base import DirectCall
from src.proj import Logger

__all__ = ['RunPipelineScript']


class RunPipelineScript(DirectCall):
    """Interactively run a pipeline script from scripts/."""

    category = 'Basic'

    def __init__(self, script_key: str | None = None, **kwargs):
        super().__init__(**kwargs)
        if script_key is not None:
            self.kwargs['script_key'] = script_key

    @property
    def script_key(self) -> str | None:
        return self.kwargs.get('script_key')

    @classmethod
    def get_description(cls, script_key: str | None = None, **kwargs) -> str:
        if script_key:
            return f'Run pipeline script [{script_key}] with interactive parameter prompts.'
        return 'Interactively pick and run a pipeline script from scripts/.'

    def run(self) -> None:
        from src.ops.scheduling.maintenance_gate import ScriptStartDeferred, script_permit
        from src.ops.scheduling.data_maintenance import priority_scope
        from src.api.cli import AskFor
        from src.shared.python_script import as_script_main
        from src.ops.tasks.param_schema import ScriptParamSchema
        from src.api.cli.script_params import prompt_script_kwargs, reusable_script_kwargs

        fixed_key = self.script_key
        runners = iter_runnable_scripts()
        if not runners:
            Logger.note('No runnable pipeline scripts found.')
            return

        if fixed_key is not None and not any(runner.script_key == fixed_key for runner in runners):
            Logger.note(f'Script [{fixed_key}] is not runnable on this machine.')
            return

        label_to_runner = {runner.format_path: runner for runner in runners}
        labels = list(label_to_runner.keys())
        loop_message = 'Run this script again?' if fixed_key else 'Run another script?'
        previous_by_script: dict[str, dict[str, Any]] = {}
        for _ in AskFor.LoopTillExit(ask=False):
            if fixed_key:
                runner = ScriptRunner.from_key(fixed_key)
            else:
                flag_script = AskFor.Options(
                    labels,
                    confirm=False,
                    multiple=False,
                    allow_back=True,
                    title='Which pipeline script to run?',
                    help_description='Select a numbered pipeline script, then review its parameters.',
                    option_help={label: runner.desc for label, runner in label_to_runner.items()},
                )
                if flag_script.exit:
                    self._handle_quit('Quit selected')
                    return
                if not flag_script.valid or flag_script.result is None:
                    continue
                runner = label_to_runner[flag_script.result]

            Logger.note(f'Selected script [{runner.script_key}]')

            main = None
            with as_script_main(runner.script):
                schema = ScriptParamSchema.from_source(runner.script)
                if schema is None:
                    try:
                        with script_permit():
                            main = self._load_main(runner)
                            schema = ScriptParamSchema.from_script(runner.script, main=main)
                    except ScriptStartDeferred:
                        return
                flag_kwargs = prompt_script_kwargs(
                    schema,
                    preset={'email': True} if runner.header.email else None,
                    previous=previous_by_script.get(runner.script_key),
                    help_description=f'Configure parameters for [{runner.script_key}] before execution.',
                )
                if not flag_kwargs.valid or flag_kwargs.result is None:
                    if fixed_key and flag_kwargs.exit:
                        self._handle_quit('Quit selected')
                        return
                    continue
                kwargs = flag_kwargs.result
                Logger.note(f'Running [{runner.script_key}]')
                try:
                    from contextlib import nullcontext

                    own_admission = runner.script_key == '1_autorun/3_rollback_update.py'
                    scope = nullcontext() if own_admission else priority_scope(runner.script.stem.partition('_')[2])
                    admission = nullcontext() if own_admission else script_permit()
                    with scope, admission:
                        if main is None:
                            main = self._load_main(runner)
                        try:
                            main(**kwargs)
                        except SystemExit as exc:
                            if exc.code not in (None, 0):
                                raise
                except ScriptStartDeferred:
                    return
                except TaskSubmissionConflict as exc:
                    Logger.warning(str(exc))
                else:
                    previous_by_script[runner.script_key] = reusable_script_kwargs(schema, kwargs)

            decision = AskFor.Retry(loop_message)
            if decision.exit:
                self._handle_quit('Quit selected')
                return
            if not decision.valid:
                return

    def _handle_quit(self, reason: str) -> None:
        if self.kwargs.get('close_on_quit'):
            from src.ops.terminal.util.pausing import EXPLICIT_QUIT_CODE

            raise SystemExit(EXPLICIT_QUIT_CODE)
        super()._handle_quit(reason)

    @staticmethod
    def _load_main(runner: ScriptRunner) -> Callable[..., Any]:
        from src.shared.dynamic_import import dynamic_modules

        for module in dynamic_modules(runner.script):
            return module.main
        raise FileNotFoundError(f'Script main not found: {runner.script}')
