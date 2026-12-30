"""Direct calls related to research of this project."""

from __future__ import annotations

from src.proj import Logger
from src.api.cli.base import DirectCall
from src.shared.python_script import as_script_main


__all__ = ['ScheduleModel']

from src.ops.scheduling.worklist_execution import ScheduleWorklist

class ScheduleModel(DirectCall):
    """Train a single schedule model."""
    category = 'Research'

    def run(self) -> None:
        from src.proj.env.schedules import available_schedules
        from src.api.cli import AskFor
        from src.api.cli.script_params import prompt_script_kwargs
        from src.ops.tasks.param_schema import ScriptParamSchema

        script = ScheduleWorklist.SCHEDULE_SCRIPT
        with as_script_main(script):
            main = None
            schema = ScriptParamSchema.from_source(script)
            if schema is None:
                main = ScheduleWorklist._load_schedule_main(script)
                schema = ScriptParamSchema.from_script(script, main=main)
            for loop in AskFor.LoopTillExit(message = 'Do you want to train another schedule model?'):
                try:
                    schedules = available_schedules()
                except (OSError, ValueError) as exc:
                    Logger.warning(f'Cannot read schedule choices: {exc}')
                    return
                if not schedules:
                    Logger.note('No schedule configs found.')
                    return
                flag_schedule = AskFor.Options(
                    schedules , confirm = False , multiple = False , allow_back = False ,
                    title = 'Which schedule model to train?',
                    help_description=(
                        'Schedule configs live under configs/schedule/. '
                        'Each name maps to a training plan (modules, dates, algo).'
                    ),
                    extra_help_lines=(
                        'Type / for magic commands (e.g. /help, /history).',
                    ),
                )
                if not loop.set_flag(flag_schedule) or flag_schedule.result is None:
                    continue

                schedule_name = flag_schedule.result
                Logger.note(f'Selected schedule [{schedule_name}]')

                flag_kwargs = prompt_script_kwargs(
                    schema,
                    preset={'schedule_name': schedule_name},
                    help_description=(
                        f'Train schedule [{schedule_name}]. '
                        'resume: continue checkpoints; short_test: truncated run; start/end: date ints.'
                    ),
                    extra_help_lines=(
                        'Review the effective defaults and submit when the parameters are ready.',
                    ),
                )
                if not loop.set_flag(flag_kwargs) or flag_kwargs.result is None:
                    continue

                kwargs = flag_kwargs.result
                Logger.note(f'Training schedule [{schedule_name}] with {kwargs}')
                if main is None:
                    main = ScheduleWorklist._load_schedule_main(script)
                from src.ops.scheduling.training_maintenance import TrainingPaused
                if isinstance(ScheduleWorklist._train_one_schedule(main, **kwargs), TrainingPaused):
                    return
