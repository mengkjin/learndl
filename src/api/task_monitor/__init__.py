"""Task monitor exports, loaded lazily so offline configuration tools stay read-only."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .core import TaskMonitorRepository, TaskPage
    from src.ops.tasks.snapshots import TaskSnapshot
    from .output import OutputCache

__all__ = ['OutputCache', 'TaskMonitorRepository', 'TaskPage', 'TaskSnapshot']


def __getattr__(name):
    if name == 'OutputCache':
        from .output import OutputCache
        return OutputCache
    if name == 'TaskSnapshot':
        from src.ops.tasks.snapshots import TaskSnapshot
        return TaskSnapshot
    if name in {'TaskMonitorRepository', 'TaskPage'}:
        from . import core
        return getattr(core, name)
    raise AttributeError(name)
