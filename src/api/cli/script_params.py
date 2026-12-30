"""Edit and confirm CLI script parameters before submitting a task."""
from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from src.api.interaction.ask import AskFlag, AskFor
from src.api.cli.script_choices import dynamic_choices
from src.ops.tasks.param_schema import ScriptParamSchema
from src.ops.tasks.script_header import ScriptHeader, ScriptParamInput
from src.proj.log import Logger
from src.proj.util.script.param_codec import (
    coerce_cli_input,
    resolve_param_type,
)
from src.shared.commands import format_python_command

__all__ = ['prompt_script_kwargs', 'reusable_script_kwargs', 'run_script_interactive']

_RUN = 'Run script'
_PREVIEW = 'Preview command'
_RESET = 'Restore current defaults'
_REUSE = 'Reuse last submission in this session'
_EXECUTION_FIELDS = frozenset({
    'email', 'source', 'task_id', 'run_id', 'request_id', 'submission_id', 'continuation_id',
})
_SENSITIVE_WORDS = frozenset({'password', 'passwd', 'secret', 'token', 'credential'})


def _sensitive(param: ScriptParamInput) -> bool:
    name = param.name.lower()
    return param.sensitive or name == 'apikey' or name.endswith('api_key') or bool(
        _SENSITIVE_WORDS.intersection(name.split('_'))
    )


def reusable_script_kwargs(schema: ScriptParamSchema, submitted: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only business parameters that this process may offer for explicit reuse."""
    return {
        param.name: submitted[param.name]
        for param in schema.params
        if param.name in submitted and param.name.lower() not in _EXECUTION_FIELDS and not _sensitive(param)
    }


def _defaults(schema: ScriptParamSchema, fixed: Mapping[str, Any]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for param in schema.params:
        if param.name in fixed:
            continue
        try:
            values[param.name] = schema.effective_default(param)
        except (TypeError, ValueError):
            values[param.name] = None
    return values | dict(fixed)


def _display(param: ScriptParamInput, value: Any) -> str:
    return '[redacted]' if _sensitive(param) and value is not None else repr(value)


def _allows_none(schema: ScriptParamSchema, param: ScriptParamInput) -> bool:
    default = schema.sig_default(param.name)
    return not param.required and (default is None or (default is inspect.Parameter.empty and param.default is None))


def _current_choices(param: ScriptParamInput) -> list[str]:
    assert param.choices is not None
    try:
        return dynamic_choices(param.choices)
    except Exception as exc:
        raise ValueError(f'Cannot refresh choices for {param.name}: {exc}') from exc


def _invalid_value(schema: ScriptParamSchema, param: ScriptParamInput, value: Any) -> str | None:
    if value is None:
        return None if _allows_none(schema, param) else 'a value is required'
    if isinstance(value, str) and not value.strip():
        return 'a value is required' if param.required else None
    if param.choices is not None:
        try:
            choices = _current_choices(param)
        except ValueError:
            return 'cannot refresh choices, try again'
        return None if value in choices else 'the option is no longer available'
    value_type = resolve_param_type(param.type, enum=param.enum)
    if isinstance(value_type, list):
        return None if value in value_type else 'select an allowed option'
    if value_type is float:
        valid_type = type(value) in (int, float)
    else:
        valid_type = type(value) is value_type
    if not valid_type:
        return f'expected {value_type.__name__}'
    if value_type in (int, float):
        if param.min is not None and value < param.min:
            return f'must be at least {param.min}'
        if param.max is not None and value > param.max:
            return f'must be at most {param.max}'
    return None


def _prompt_value(schema: ScriptParamSchema, param: ScriptParamInput, value: Any) -> AskFlag[Any]:
    title = f'{param.desc or param.name} (current: {_display(param, value)})'
    if param.choices is not None:
        try:
            options = _current_choices(param)
        except ValueError as exc:
            Logger.warning(str(exc))
            return AskFlag('invalid')
    else:
        value_type = resolve_param_type(param.type, enum=param.enum)
        if isinstance(value_type, list):
            options = value_type
        elif value_type is bool:
            options = [True, False]
        else:
            options = None
    if options is not None:
        if _allows_none(schema, param) and None not in options:
            options = [None, *options]
        if not options:
            Logger.warning(f'[{param.name}] has no available options.')
            return AskFlag('invalid')
        return AskFor.Options(options, confirm=False, multiple=False, use_checkbox=True, title=title,
                              print_options=False, help_description=param.desc)
    while True:
        flag = AskFor.String(title=f'{title} (empty keeps the current value)', masked=_sensitive(param),
                             help_description=param.desc or f'Enter a value for [{param.name}].')
        if not flag.valid:
            return flag
        assert flag.result is not None
        try:
            selected = (coerce_cli_input(param, flag.result, sig_default=schema.sig_default(param.name))
                        if flag.result.strip() else value)
        except (TypeError, ValueError) as exc:
            Logger.error(f'Invalid value for [{param.name}]' if _sensitive(param) else f'[{param.name}]: {exc}')
            continue
        if error := _invalid_value(schema, param, selected):
            Logger.error(f'[{param.name}]: {error}.')
            continue
        return AskFlag('valid').set_result([selected])


def _preview(schema: ScriptParamSchema, values: Mapping[str, Any]) -> None:
    from src.ops.tasks.recorder import BackendTaskRecorder

    secrets = {param.name for param in schema.params if _sensitive(param)}
    arguments = []
    for name, value in values.items():
        if name in secrets:
            value = '<redacted>'
        elif isinstance(value, str) and (not value or BackendTaskRecorder.coerce_argument(value) != value):
            value = repr(value)
        arguments.append(f'--{name}={value}')
    command = format_python_command(schema.script_path, args=arguments, module='src.shared.python_script')
    Logger.stdout(command, vb_level=0)


def prompt_script_kwargs(
    schema: ScriptParamSchema,
    *,
    preset: dict[str, Any] | None = None,
    skip: frozenset[str] = frozenset(),
    previous: Mapping[str, Any] | None = None,
    help_description: str = '',
    extra_help_lines: tuple[str, ...] = (),
) -> AskFlag[dict[str, Any]]:
    """Show current values and accept only an explicit, freshly validated submission."""
    if not AskFor.check_interactive():
        return AskFlag('exit')

    fixed = dict(preset or {})
    prior = reusable_script_kwargs(schema, previous or {})
    fields = {param.name: param for param in schema.params}
    edits = {f'Edit {param.name}': param for param in schema.params
             if param.name not in fixed and param.name not in skip}
    edit_help = {label: param.desc for label, param in edits.items()}
    values = _defaults(schema, fixed)
    needs_selection: set[str] = set()
    # Standalone tools such as model comparison have their own argparse grammar.
    standalone = schema.script_path.is_file() and ScriptHeader.read_from_file(schema.script_path).entrypoint == 'standalone'
    choices = [_RUN, *([] if standalone else [_PREVIEW]), _RESET, *([_REUSE] if prior else []), *edits]

    while True:
        for param in schema.params:
            note = ' (fixed)' if param.name in fixed else ' (required)' if param.required else ''
            Logger.stdout(f'{param.name}{note} = {_display(param, values[param.name])}', indent=1, vb_level=0)
        choice = AskFor.Options(
            choices, confirm=False, multiple=False, title='Script parameters',
            help_description=help_description or 'Edit the current values, preview the command, or run the script.',
            option_help=edit_help, extra_help_lines=extra_help_lines,
        )
        if choice.exit:
            return AskFlag('exit')
        if not choice.valid or choice.result is None:
            continue
        action = choice.result
        if action == _PREVIEW:
            _preview(schema, values)
        elif action == _RESET:
            values = _defaults(schema, fixed)
            needs_selection.clear()
        elif action == _REUSE:
            values = _defaults(schema, fixed)
            needs_selection.clear()
            for name, value in prior.items():
                if name in fixed or name in skip:
                    continue
                if reason := _invalid_value(schema, fields[name], value):
                    needs_selection.add(name)
                    Logger.warning(f'Previous value for [{name}]: {reason}. Select a new value.')
                else:
                    values[name] = value
        elif action == _RUN:
            errors = {
                param.name: _invalid_value(schema, param, values[param.name]) for param in schema.params
                if param.name not in skip
            }
            errors.update(dict.fromkeys(needs_selection, 'select a new value'))
            if not any(errors.values()):
                return AskFlag('valid').set_result([values])
            for name, reason in errors.items():
                if reason:
                    Logger.warning(f'[{name}]: {reason}.')
        else:
            param = edits[action]
            selected = _prompt_value(schema, param, values[param.name])
            if selected.valid:
                values[param.name] = selected.result
                needs_selection.discard(param.name)


def run_script_interactive(
    script_key: str,
    *,
    preset: dict[str, Any] | None = None,
    main: Callable[..., Any] | None = None,
) -> AskFlag[dict[str, Any]]:
    """Load a pipeline script, edit its parameters, and execute on submission."""
    from src.ops.tasks import ScriptRunner
    from src.shared.dynamic_import import dynamic_modules

    runner = ScriptRunner.from_key(script_key)
    resolved_main = main
    schema = ScriptParamSchema.from_source(Path(runner.script)) if resolved_main is None else None
    if resolved_main is None and schema is None:
        for module in dynamic_modules(runner.script):
            resolved_main = module.main
            break
        if resolved_main is None:
            raise FileNotFoundError(f'Script main not found: {runner.script}')

    if schema is None:
        schema = ScriptParamSchema.from_script(Path(runner.script), main=resolved_main)
    flag = prompt_script_kwargs(schema, preset=preset)
    if flag.valid and flag.result is not None:
        if resolved_main is None:
            for module in dynamic_modules(runner.script):
                resolved_main = module.main
                break
            if resolved_main is None:
                raise FileNotFoundError(f'Script main not found: {runner.script}')
        resolved_main(**flag.result)
    return flag
