"""Find executable project and dashboard code changed since service startup."""
from __future__ import annotations

from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
import sys

from src.ops.paths import ROOT

__all__ = ['changed_code', 'project_code', 'dashboard_code', 'capture_project_code']

_DASHBOARD_PACKAGES = {
    'tensorboard': ('tensorboard', 'tensorboard_data_server'),
    'optuna': ('optuna_dashboard', 'optuna'),
}
_EXECUTABLE = {'.py', '.so', '.dylib', '.pyd', '.zip'}

_project_sources: dict[Path, tuple[int, bytes]] | None = None


def capture_project_code() -> None:
    """Record content before accepting requests, including sources imported lazily."""
    global _project_sources
    sources = {}
    for path in (ROOT / 'src').rglob('*.py'):
        try:
            sources[path] = (path.stat().st_ctime_ns, sha256(path.read_bytes()).digest())
        except OSError:
            continue
    _project_sources = sources


def changed_code(paths, started: float) -> list[str]:
    """Compare source write times with the identity's startup time."""
    changed = []
    for path in sorted(set(paths)):
        try:
            newer = path.stat().st_ctime > started
        except FileNotFoundError:
            newer = True
        except OSError:
            continue
        if newer:
            changed.append(str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path))
    return changed


def project_code(started: float) -> list[str]:
    """Only warn about imported project code. Page assets are read on request."""
    sources = []
    for module in tuple(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if isinstance(filename, str):
            path = Path(filename)
            if path.suffix == '.py' and path.is_relative_to(ROOT / 'src'):
                sources.append(path)
    baseline = _project_sources
    if baseline is None:
        return changed_code(sources, started)
    changes = []
    for path in sorted(set(sources)):
        saved = baseline.get(path)
        if saved is None or saved[0] > int(started * 1_000_000_000):
            # A source changed during startup may already have been imported
            # from the old bytes. Without a baseline, use the write-time check.
            changes.extend(changed_code([path], started))
            continue
        stamp, digest = saved
        try:
            if path.stat().st_ctime_ns == stamp or sha256(path.read_bytes()).digest() == digest:
                continue
        except FileNotFoundError:
            pass
        except OSError:
            continue
        changes.append(path.relative_to(ROOT).as_posix())
    return changes


def dashboard_code(kind: str, started: float) -> list[str]:
    """Check the installed entry packages used by a managed dashboard."""
    sources = []
    for package in _DASHBOARD_PACKAGES[kind]:
        spec = find_spec(package)
        if spec and spec.submodule_search_locations:
            for location in spec.submodule_search_locations:
                root = Path(location)
                sources.extend(path for path in root.rglob('*') if path.suffix in _EXECUTABLE)
    return changed_code(sources, started)
