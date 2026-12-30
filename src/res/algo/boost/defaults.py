"""Boost search defaults independent of optimization and backend imports."""
from __future__ import annotations

from src.proj import MACHINE

__all__ = ['DEFAULT_N_TRIALS']

DEFAULT_N_TRIALS = 50 if MACHINE.platform_server else 20
