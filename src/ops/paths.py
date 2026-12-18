"""Checkout locations only; no project initialization or runtime-state migration."""
from __future__ import annotations

__all__ = [
    'project_root',
    'ROOT',
    'MONITOR_STATE',
    'config_directory',
    'autofix_manifest',
]
from pathlib import Path

from src.shared.project_root import find_project_root


def project_root() -> Path:
    """Locate the checkout containing the automation code."""
    return find_project_root(__file__)


ROOT = project_root()
MONITOR_STATE = ROOT / '.local_resources' / 'learndl_monitor'


def config_directory(directory: Path | None = None, *, root: Path = ROOT) -> Path:
    """Map only the old built-in directory; custom config directories are unchanged."""
    root = root.resolve()
    if directory is None or directory.resolve() == root / 'runs/scheduling':
        return root / 'configs/automation'
    return directory.resolve()


def autofix_manifest(root: Path = ROOT) -> Path:
    return root / 'configs/automation/autofix.yaml'
