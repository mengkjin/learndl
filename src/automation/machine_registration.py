"""Explicitly register this host or bind it to an existing checkout-local profile."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile

from src.automation.console import logger
from src.shared.file_ops import fsync_dir
from src.shared.machine_config import MachineProfile, interpreter_hint_path, machine_identity, read_machine_registry
from src.shared.project_root import find_project_root

__all__ = ['register_machine', 'main']


def _write_config(path: Path, data: dict) -> None:
    if path.suffix == '.json':
        payload = json.dumps(data, ensure_ascii=False, indent=2)
    else:
        import yaml
        payload = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
        fsync_dir(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def register_machine(
    root: Path, *, name: str | None = None, production_root: Path | None = None,
    python: Path | None = None, cuda_server: bool = False, updatable: bool = False,
    emailable: bool = False,
) -> MachineProfile:
    """Register an explicit profile and publish its host binding under one writer lock."""
    import portalocker

    identity, hostname = machine_identity()
    name = name or hostname
    if not name or any(ch in name for ch in ('/', '\\', '\0')):
        raise ValueError('A machine name must be a single nonempty name')
    if python is not None and not shutil.which(str(python.absolute())):
        raise ValueError(f'The selected Python is not executable: {python}')
    secret = root / '.secret'
    secret.mkdir(mode=0o700, exist_ok=True)
    binding = secret / f'machine_name.{identity}.yaml'
    with portalocker.Lock(secret / 'machine-registration.lock', timeout=10):
        registry, profiles = read_machine_registry(secret)
        if name in profiles:
            if any((production_root, python, cuda_server, updatable, emailable)):
                raise ValueError(f'Profile {name!r} already exists. Bind it by name or edit its configuration.')
            profile = MachineProfile(**profiles[name])
            if profile.name != name:
                raise ValueError(f'Machine profile {name!r} declares the name {profile.name!r}')
        else:
            profile = MachineProfile(
                name=name, main_path=str((production_root or root).resolve()),
                python_path=str((python or Path(sys.executable)).absolute()),
                cuda_server=cuda_server, updatable=updatable, emailable=emailable,
            )
            _write_config(registry, profiles | {name: asdict(profile)})
        _write_config(binding, {'name': name})
        _write_config(interpreter_hint_path(secret), {'python_path': profile.python_path})
    return profile


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', help='Profile name, defaulting to the short hostname.')
    parser.add_argument('--production-root', type=Path)
    parser.add_argument('--python', type=Path)
    parser.add_argument('--cuda-server', action='store_true')
    parser.add_argument('--updatable', action='store_true')
    parser.add_argument('--emailable', action='store_true')
    options = parser.parse_args(argv)
    try:
        profile = register_machine(find_project_root(__file__), **vars(options))
    except (OSError, ValueError, TypeError) as exc:
        logger.error(str(exc))
        return 1
    logger.info(f'Registered machine {profile.name!r} for {profile.main_path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
