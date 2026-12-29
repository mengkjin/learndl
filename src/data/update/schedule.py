"""Order data updaters by readiness stage and declared dependencies."""
from __future__ import annotations

from collections.abc import Mapping
from enum import IntEnum, auto

__all__ = ['UpdateStage', 'ordered_names']


class UpdateStage(IntEnum):
    """Execution boundaries after validated core downloads."""

    AFTER_CORE = auto()
    SELLSIDE = auto()
    AFTER_SELLSIDE = auto()
    RISK = auto()
    AFTER_RISK = auto()


def ordered_names(registry: Mapping[str, object]) -> list[str]:
    """Validate the complete plan, then pick the earliest ready updater at each step."""
    stages = {name: getattr(updater, 'UPDATE_STAGE', UpdateStage.AFTER_RISK)
              for name, updater in registry.items()}
    dependencies = {name: set(getattr(updater, 'DEPENDS_ON', ())) for name, updater in registry.items()}
    for name, stage in stages.items():
        if not isinstance(stage, UpdateStage):
            raise ValueError(f'Invalid update stage for {name}: {stage!r}')
    for name, required in dependencies.items():
        for parent in required:
            if parent not in stages:
                raise ValueError(f'Missing or cyclic updater dependencies: {name} requires {parent}')
            if stages[parent] > stages[name]:
                raise ValueError(f'{name} cannot depend on later stage {parent}')
    pending = sorted(registry, key=lambda name: (stages[name], getattr(registry[name], 'UPDATE_ORDER', 0), name))
    ordered: list[str] = []
    while pending:
        ready = next((name for name in pending if dependencies[name].issubset(ordered)), None)
        if ready is None:
            raise ValueError(f'Missing or cyclic updater dependencies: {pending}')
        ordered.append(ready)
        pending.remove(ready)
    return ordered
