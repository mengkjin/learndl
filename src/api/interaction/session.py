"""Session control signals and checkout watching shared by interactive callers."""
from __future__ import annotations

from src.shared.git import git_head

__all__ = [
    'ProcessMagicInput',
    'ProcessReload',
    'ProcessSpawn',
    'ProcessSpawnDown',
    'ProcessQuit',
    'GitHeadWatcher',
]


class ProcessMagicInput(Exception):
    """Base signal for magic commands that alter the running DirectCall session."""

    def __init__(self, reason: str = '') -> None:
        self.reason = reason
        super().__init__(reason)


class ProcessReload(ProcessMagicInput):
    """Signal that the current process should exec-restart to pick up new code."""

class ProcessSpawn(ProcessMagicInput):
    """Signal that the same DirectCall should open in a new terminal pane."""

class ProcessSpawnDown(ProcessMagicInput):
    """Signal that the same DirectCall should open in a new terminal pane below."""

class ProcessQuit(ProcessMagicInput):
    """Signal that the current process should exit cleanly."""


class GitHeadWatcher:
    """Track git HEAD; report when it changes from the baseline captured at init."""

    def __init__(self) -> None:
        self._baseline = git_head()

    @property
    def active(self) -> bool:
        return self._baseline is not None

    def changed(self) -> bool:
        if self._baseline is None:
            return False
        current = git_head()
        return current is not None and current != self._baseline
