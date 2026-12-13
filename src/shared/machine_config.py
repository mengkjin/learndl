"""Read checkout-local machine profiles without registering the host."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import socket
from typing import Any

__all__ = ['MachineProfile', 'UnknownMachineError', 'machine_identity',
           'read_interpreter_hint', 'interpreter_hint_path', 'read_machine_registry', 'resolve_machine_profile']


class UnknownMachineError(RuntimeError):
    """The checkout has no declared profile for the local machine."""


@dataclass(frozen=True)
class MachineProfile:
    """Published host settings shared by business startup and explicit registration."""

    name: str
    cuda_server: bool
    main_path: str
    python_path: str
    share_folder: str | None = None
    mosek_lic_path: str | None = None
    updatable: bool = False
    emailable: bool = False
    nickname: str = ''

    def __post_init__(self) -> None:
        if not self.name or not Path(self.main_path).is_absolute() or not Path(self.python_path).is_absolute():
            raise ValueError('A machine profile needs a name and absolute production and Python paths')
        if any(type(flag) is not bool for flag in (self.cuda_server, self.updatable, self.emailable)):
            raise ValueError('Machine capabilities must be booleans')
        if not self.nickname:
            object.__setattr__(self, 'nickname', self.name)

    @property
    def belong_to_hfm(self) -> bool:
        return self.name.lower().startswith(('hno', 'hpo'))

    @property
    def belong_to_jinmeng(self) -> bool:
        return 'jinmeng' in self.name.lower()

    @property
    def hfm_factor_dir(self) -> Path | None:
        return Path('//hfm-pubshare/HFM各部门共享/量化投资部/龙昌伦/Alpha') if self.belong_to_hfm else None


def machine_identity() -> tuple[str, str]:
    """Use the installed machine ID and the legacy short hostname."""
    import machineid

    identity = machineid.id()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', identity):
        raise ValueError('Invalid local machine identity')
    return identity, socket.gethostname().split('.', 1)[0]


def _read_mapping(path: Path) -> dict[str, Any]:
    if path.suffix == '.json':
        data = json.loads(path.read_text(encoding='utf-8'))
    else:
        import yaml
        data = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError(f'Expected a mapping in {path}')
    return data


def interpreter_hint_path(secret: Path) -> Path:
    """Locate the registration receipt for this host without external dependencies."""
    hostname = socket.gethostname().split('.', 1)[0].lower()
    digest = sha256(hostname.encode()).hexdigest()[:16]
    return secret / f'launcher.{digest}.json'


def read_interpreter_hint(secret: Path) -> str | None:
    """Read the registered interpreter from a standard-library-only bootstrap."""
    try:
        python = _read_mapping(interpreter_hint_path(secret)).get('python_path')
    except FileNotFoundError:
        return None
    return python if isinstance(python, str) and Path(python).is_absolute() else None


def read_machine_registry(secret: Path) -> tuple[Path, dict[str, Any]]:
    """Select the existing YAML or JSON registry, preserving its format."""
    default = secret / 'machines.yaml'
    for path in (default, default.with_suffix('.json')):
        if path.is_file():
            return path, _read_mapping(path)
    return default, {}


def resolve_machine_profile(secret: Path) -> MachineProfile:
    """Read a bound profile or an already declared hostname without writing state."""
    identity, hostname = machine_identity()
    _, profiles = read_machine_registry(secret)
    binding = secret / f'machine_name.{identity}.yaml'
    for path in (binding, binding.with_suffix('.json')):
        if path.is_file():
            name = _read_mapping(path).get('name')
            break
    else:
        name = hostname
    profile = profiles.get(name) if isinstance(name, str) else None
    if not isinstance(profile, dict):
        raise UnknownMachineError(
            f'Machine {name!r} is missing from the registered profiles at {secret}. '
            'Run python -m src.automation.machine_registration in this checkout.'
        )
    selected = MachineProfile(**profile)
    if selected.name != name:
        raise ValueError(f'Machine profile {name!r} declares the name {selected.name!r}')
    return selected
