"""Status vocabulary shared by the task store, queue and monitor."""
from __future__ import annotations

from typing import Literal, TypeAlias

__all__ = ['RunStatus', 'ACTIVE_STATUSES', 'FINISHED_STATUSES', 'FAILURE_STATUSES']

RunStatus: TypeAlias = Literal['starting', 'running', 'complete', 'error', 'killed', 'paused', 'skipped']
ACTIVE_STATUSES = ('starting', 'running')
FINISHED_STATUSES = ('complete', 'error', 'killed', 'skipped', 'paused')
FAILURE_STATUSES = ('error', 'killed')
