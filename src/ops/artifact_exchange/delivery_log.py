"""Route exchange diagnostics through the current task or the standalone project logger."""
from __future__ import annotations

from src.proj.util.script.task_context import CURRENT_TASK

__all__ = ['delivery_log']


def delivery_log(message, *, failed=False, owner=None):
    owner = owner if owner is not None else CURRENT_TASK.get()
    logger = getattr(owner, 'logger', None)
    if logger is not None:
        (logger.warning if failed else logger.note)('[artifacts] ' + message, vb_level=0)
    else:
        from src.proj import Logger
        (Logger.warning if failed else Logger.info)('[artifacts] ' + message)
