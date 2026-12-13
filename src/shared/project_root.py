"""Identify the checkout containing an explicit file or directory."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

__all__ = ['checkout_python', 'execute_in_checkout', 'find_project_root']


def find_project_root(anchor: str | Path) -> Path:
    """Return the nearest checkout root without loading any machine configuration."""
    resolved = Path(anchor).resolve()
    start = resolved if resolved.is_dir() else resolved.parent
    for parent in (start, *start.parents):
        if (parent / 'pyproject.toml').is_file() and (parent / 'src').is_dir():
            return parent
    raise RuntimeError(f'Cannot locate the learndl checkout from {resolved}')


def checkout_python(root: Path) -> str:
    """Select the checkout interpreter with an optional registered fallback."""
    if override := os.environ.get('LEARNDL_PYTHON'):
        candidate = root / override
        result = shutil.which(str(candidate)) if candidate.is_file() else shutil.which(override)
        if result is None:
            raise FileNotFoundError(f'LEARNDL_PYTHON is not executable: {override}')
        return str(Path(result).absolute())
    relative = '.venv/Scripts/python.exe' if os.name == 'nt' else '.venv/bin/python'
    local = root / relative
    if shutil.which(str(local)):
        return str(local)
    from .machine_config import UnknownMachineError, read_interpreter_hint, resolve_machine_profile

    secret = root / '.secret'
    hint = read_interpreter_hint(secret)
    if hint and shutil.which(hint):
        return hint
    if (secret / 'machines.yaml').is_file() or (secret / 'machines.json').is_file():
        try:
            configured = resolve_machine_profile(secret).python_path
        except (ModuleNotFoundError, UnknownMachineError):
            pass
        else:
            if shutil.which(configured):
                return configured
    return sys.executable


def execute_in_checkout(root: Path, command: list[str]) -> int:
    """Run the selected program with the checkout as its working directory."""
    if sys.platform == 'win32':
        # subprocess quotes argv for CreateProcess. CRT exec does not preserve argument boundaries.
        return subprocess.run(command, cwd=root).returncode
    os.chdir(root)
    os.execv(command[0], command)
