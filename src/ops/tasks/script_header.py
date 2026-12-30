"""Parse script headers and normalize parameter declarations without importing the runner."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
from typing import Any, ClassVar, Literal, TypeAlias

import yaml

from src.proj import Base, MACHINE
from src.proj.util.script.param_codec import ChoiceSource, ScriptParamType, normalize_parameter_type

__all__ = ['ReadyStatus', 'ScriptHeader', 'ScriptParamInput']

ReadyStatus: TypeAlias = Literal[0, 1, 2, 3]


@dataclass
class ScriptHeader:
    """YAML front-matter extracted from a pipeline script's leading comment block.

    The parser reads lines prefixed with ``#`` until it hits a blank line or a
    line matching one of the ``exit_patterns``.  The resulting YAML string is
    loaded into this dataclass.

    Attributes
    ----------
    coding, author, date:
        Informational metadata fields.
    description:
        Short human-readable description shown in the UI.
    content:
        Longer body text (markdown) shown on the script detail page.
    todo:
        Pending work notes shown on the script detail page.
    email:
        Whether to send an email notification on task completion.
    mode:
        Execution mode — ``'shell'`` (via shell subprocess) or ``'os'`` (os.system).
    blacklist:
        Machine-name blocklist; the script is disabled on listed machines.
    parameters:
        Ordered dict of parameter definitions forwarded to :class:`ScriptParamInput`.
    file_editor:
        Config dict for an optional in-page YAML file editor widget.
    file_previewer:
        Config dict for an optional in-page file previewer widget.
    disabled:
        If True the script is treated as unavailable.
    """
    coding: str = 'utf-8'
    author: str = 'jinmeng'
    date: str = '2024-11-27'
    description: str = ''
    content: str = ''
    todo: str = ''
    email: bool = False
    mail_sync: bool | None = None
    mode: Base.lit.RunScriptMode = 'shell'
    blacklist: dict[str, list[str]] = field(default_factory=dict)
    parameters: dict[str, Any] = field(default_factory=dict)
    file_editor: dict[str, Any] = field(default_factory=dict)
    file_previewer: dict[str, Any] = field(default_factory=dict)
    disabled: bool = False
    autofix: bool = False
    entrypoint: Literal['pipeline', 'standalone'] = 'pipeline'

    header_pattern : ClassVar[str] = r'^#(.*)'
    exit_patterns : ClassVar[tuple[str, ...]] = (r'^# exit.*', r'^$')
    ignore_patterns : ClassVar[tuple[str, ...]] = (r'^#!.*', r'^# coding:.*')

    def __post_init__(self) -> None:
        """Validate ``mode`` after dataclass initialisation."""
        if self.entrypoint not in ('pipeline', 'standalone'):
            raise ValueError(f'Invalid script entrypoint: {self.entrypoint}')
        if self.mode not in ['shell', 'os']:
            raise ValueError(f'Invalid mode: {self.mode}')

    def get_param_inputs(self) -> list[ScriptParamInput]:
        """Return the list of :class:`ScriptParamInput` objects built from ``parameters``."""
        return ScriptParamInput.from_dict(self.parameters)

    @classmethod
    def read_from_file(cls, path: Path, *, strict: bool = False, allow_empty: bool = False) -> ScriptHeader:
        """Parse YAML front-matter from *path* and return a populated :class:`ScriptHeader`.

        Read or parse failures raise in strict mode. The menus use a disabled
        header so an invalid script cannot break script discovery. Hidden
        diagnostics may opt out of a header entirely with allow_empty.
        """
        yaml_lines: list[str] = []
        try:
            with open(path, encoding='utf-8') as file:
                for line in file:
                    stripped_line = line.strip()
                    if any(re.match(pattern, stripped_line) for pattern in cls.ignore_patterns):
                        continue
                    elif any(re.match(pattern, stripped_line) for pattern in cls.exit_patterns):
                        break
                    elif match := re.match(cls.header_pattern, stripped_line):
                        yaml_lines.append(match.group(1))

            yaml_str = '\n'.join(yaml_lines)
            if allow_empty and not yaml_str.strip():
                return cls(description=path.name)
            parsed = yaml.safe_load(yaml_str)
            if strict and (not isinstance(parsed, dict) or not parsed.get('description')):
                raise ValueError('A YAML header with a script description is required')
            kwargs = parsed or {}
            if not isinstance(kwargs, dict):
                raise ValueError('Script header must be a YAML mapping')
            kwargs['description'] = kwargs.get('description') or path.name
            return cls(**kwargs)
        except FileNotFoundError:
            if strict:
                raise
            kwargs = {
                'disabled': True,
                'content': f'file not found : {path}',
                'description': 'file not found'
            }
        except yaml.YAMLError as e:
            if strict:
                raise ValueError(f'Invalid YAML header: {e}') from e
            kwargs = {
                'disabled': True,
                'content': f'YAML parsing error : {e}',
                'description': 'YAML parsing error'
            }
        except Exception as e:
            if strict:
                raise
            kwargs = {
                'disabled': True,
                'content': f'read file error : {e}',
                'description': 'read file error'
            }

        return cls(**kwargs)

    @property
    def ready(self) -> ReadyStatus:
        """
        check if the script is ready to run
        0: disabled or blacklisted
        1: at least one parameter is required
        2: ready to run with all parameters not required
        3: ready to run with no parameter
        """
        if self.disabled or MACHINE.name in self.blacklist.get('machine', []):
            return 0
        if not self.parameters:
            return 3
        elif not any(param.get('required' , False) for param in self.parameters.values()):
            return 2
        else:
            return 1


@dataclass
class ScriptParamInput:
    """Type-safe descriptor for a single script parameter.

    Attributes
    ----------
    script_key:
        Script key (used as the cache key).
    name:
        Parameter name (used as the CLI flag and widget key).
    type:
        Type specifier string (``'str'``, ``'int'``, ``'float'``, ``'bool'``,
        ``'list'``, ``'tuple'``, ``'enum'``) or a list/tuple of string options.
    desc:
        Short description shown as placeholder or tooltip.
    required:
        Whether a non-empty value must be supplied before the script can run.
    default:
        Default value pre-filled in the widget.
    min, max:
        Optional bounds for numeric types.
    prefix:
        CLI prefix prepended to the value when building the command string.
    enum:
        Enumeration values for ``list``/``tuple``/``enum`` types.
    sensitive:
        Redact the value in the form and command preview, and exclude it from session reuse.
    """
    name: str
    type: ScriptParamType
    desc: str
    required: bool = False
    default: Any = None
    min: Any = None
    max: Any = None
    prefix: str = ''
    enum: list[str] | None = None
    sensitive: bool = False
    choices: ChoiceSource | None = None

    def __post_init__(self) -> None:
        try:
            self.type, self.choices = normalize_parameter_type(self.type, self.choices, enum=self.enum)
        except ValueError as exc:
            raise ValueError(f'{self.name}: {exc}') from exc

    @classmethod
    def from_dict(cls, param_inputs: dict[str, dict[str, Any]]) -> list[ScriptParamInput]:
        """Build a list of :class:`ScriptParamInput` instances from a raw parameters dict."""
        return [cls(name = name, **param_inputs[name]) for name in param_inputs]

    def as_dict(self) -> dict[str, Any]:
        """Serialise this instance to a plain dict."""
        return asdict(self)
