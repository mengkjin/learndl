"""Build restart commands for DirectCall launchers."""
from __future__ import annotations

import base64
import json
from typing import Any

from src.shared.project_root import checkout_python, find_project_root

__all__ = ['build_direct_call_script', 'build_exec_argv']


def build_direct_call_script(cls: type[Any], kwargs: dict[str, Any]) -> str:
    """Build the ``python -c`` script body for a DirectCall invocation.

    Kwargs are base64-encoded JSON so the payload survives Windows WezTerm/cmd
    nested quoting (which rewrites ``'`` → ``"`` and can strip string quotes).
    """
    payload = base64.b64encode(
        json.dumps(kwargs, separators=(',', ':'), ensure_ascii=True).encode('utf-8')
    ).decode('ascii')
    return (
        f'from {cls.__module__} import {cls.__name__};'
        f'import base64,json;'
        f'{cls.__name__}.go(**json.loads(base64.b64decode("{payload}")))'
    )


def build_exec_argv(cls: type[Any], kwargs: dict[str, Any]) -> list[str]:
    """Build argv for ``os.execvp`` to restart a DirectCall with the same kwargs."""
    root = find_project_root(__file__)
    return [checkout_python(root), '-c', build_direct_call_script(cls, kwargs)]
