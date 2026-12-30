"""Signal a resumable interruption without binding research code to a scheduler."""
from __future__ import annotations

__all__ = ['TrainingPaused', 'RLPause']


class TrainingPaused(BaseException):
    """Unwind the fit pipeline and ScriptTool without completing the training."""

    def __init__(self, ticket):
        self.ticket = ticket
        super().__init__(f'Training paused for {ticket["maintenance"]["kind"]}')


class RLPause(TrainingPaused):
    """Control flow after saving experiment state and before releasing resources."""

    def __init__(self, reason: dict):
        self.reason = reason
        super().__init__({'maintenance': reason})
