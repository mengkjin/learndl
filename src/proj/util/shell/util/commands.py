"""Helpers to build shell commands (e.g. run a Python file)."""

from __future__ import annotations

import re
import shlex
import sys
import subprocess
from pathlib import Path
from typing import Any
from collections.abc import Sequence

from src.proj.core import strPath

__all__ = ["format_python_argv", "format_python_command", "to_shell_string", "guess_command_title"]

def _win_cmd_quote(s: str) -> str:
    """Quote one Windows argument for Python's argv parser."""
    quoted = subprocess.list2cmdline([s])
    if quoted.startswith('"'):
        return quoted
    trailing_slashes = len(s) - len(s.rstrip('\\'))
    return '"' + quoted + '\\' * trailing_slashes + '"'


# If these appear in a token, it must be quoted for ``start cmd /c "…"`` / nested cmd lines.
_WIN_CMD_NEED_QUOTE = frozenset(' \t&|^<>()%"')


def _win_cmd_token(s: str) -> str:
    """
    One argument for a ``cmd.exe`` line: omit quotes when safe (typical paths without spaces).

    Extra ``"`` inside ``start cmd /c "…"`` often breaks parsing and makes Python treat
    ``python.exe`` as a ``.py`` file (SyntaxError ``\\x90``).
    """
    if not s:
        return '""'
    if any(ch in s for ch in _WIN_CMD_NEED_QUOTE):
        return _win_cmd_quote(s)
    return s

def to_shell_string(cmd_list : Sequence[Any] | str) -> str:
    """Convert an argv sequence to a properly-quoted shell string, or pass a string through unchanged."""
    if isinstance(cmd_list, str):
        return cmd_list
    if sys.platform == "win32":
        return subprocess.list2cmdline([str(x) for x in cmd_list])
    else:
        return ' '.join(shlex.quote(str(x)) for x in cmd_list)

def format_python_argv(
    script: strPath,
    args: Sequence[str] | None = None,
    kwargs: dict[str, Any] | None = None,
    *,
    py_path: str | None = None,
    module: str | None = None,
) -> list[str]:
    """Build a Python argv for direct execution or shell display."""
    exe = py_path or sys.executable
    parts = ['uv', 'run', '--frozen'] if exe.startswith('uv run') else [exe]
    if module:
        parts.extend(('-m', module))
    parts.append(str(Path(script).resolve()))
    if args:
        parts.extend(args)
    if kwargs:
        for key, value in kwargs.items():
            token = str(value)
            if token.strip():
                if token.startswith('--'):
                    parts.append(f'--{key}={token}')
                else:
                    parts.extend((f'--{key}', token))
    return parts


def format_python_command(
    script: strPath,
    args: Sequence[str] | None = None,
    kwargs: dict[str, Any] | None = None,
    *,
    py_path: str | None = None,
    module: str | None = None,
) -> str:
    """Return a shell command with the arguments quoted for the target platform."""
    argv = format_python_argv(script, args, kwargs, py_path=py_path, module=module)
    quote = _win_cmd_token if sys.platform == 'win32' else shlex.quote
    return ' '.join(quote(arg) for arg in argv)


def guess_command_title(command: str) -> str | None:
    """
    extract .py filename from command:
        python3 any/path/name.py
        python.exe any/path/name.py
        uv run --frozen any/path/name.py
        python C:\\my folder\\app.py   #support space in path
    return filename (e.g. name.py), return None if not matched
    """
    pattern = re.compile(
        r'(?:python[\d.]*(?:\.exe)?|uv\s+run)\s+(.*?\.py)(?=[\s;]|$)',
        re.IGNORECASE
    )
    match = pattern.search(command)
    if not match:
        return None
    
    full_path = match.group(1)
    normalized = full_path.replace('\\', '/')
    filename = normalized.split('/')[-1]
    return filename