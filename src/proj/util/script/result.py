"""Explicit business results returned by a script to its lifecycle wrapper."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

__all__ = ['ScriptResult', 'TrainingCudaUnavailable']


class TrainingCudaUnavailable(RuntimeError):
    """Training must wait for CUDA on this server."""


@dataclass(frozen=True, slots=True)
class ScriptResult:
    outcome: Literal['success', 'skipped', 'deferred']
    reason: str = ''

    def __post_init__(self):
        if self.outcome not in ('success', 'skipped', 'deferred'):
            raise ValueError(f'Invalid script outcome: {self.outcome}')
        if self.outcome != 'success' and not self.reason.strip():
            raise ValueError(f'{self.outcome} requires a reason')

    @classmethod
    def success(cls, reason: str = ''):
        return cls('success', reason)

    @classmethod
    def skipped(cls, reason: str):
        return cls('skipped', reason)

    @classmethod
    def deferred(cls, reason: str):
        return cls('deferred', reason)
