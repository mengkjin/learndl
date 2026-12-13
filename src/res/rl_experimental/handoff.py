"""Priority checks at durable RL work boundaries."""
from __future__ import annotations

__all__ = ['RLPause', 'check_priority']

from typing import Callable

from src.automation.scheduling.training_maintenance import TrainingPaused


class RLPause(TrainingPaused):
    """Control flow after saving experiment state and before releasing resources."""

    def __init__(self, reason: dict):
        self.reason = reason
        super().__init__({'maintenance': reason})


def check_priority(save: Callable[[], None] | None = None) -> None:
    """Save the current unit before yielding to shared training admission."""
    from src.automation.scheduling.training_scheduler import current, pause_request, request_kind

    active = current()
    if not active or request_kind(active) != 'rl':
        return
    if reason := pause_request():
        if save is not None:
            save()
        raise RLPause(reason)
    from src.automation.scheduling import research_pause

    if save is None or not (reason := research_pause.checkpoint_request()):
        return
    if not research_pause.mark_saving(reason):
        return
    try:
        save()
    except Exception:
        research_pause.mark_saving(reason, 'save_failed')
        return
    if research_pause.commit_checkpoint(reason, lambda: None):
        raise RLPause(reason)
