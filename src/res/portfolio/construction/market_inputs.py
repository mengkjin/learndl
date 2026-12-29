"""Scope prepared market data to one construction run."""
from __future__ import annotations

from contextvars import ContextVar
from typing import Protocol, TypeAlias

import numpy as np
import pandas as pd

__all__ = ['Quote', 'MarketInputs', 'CURRENT']

Quote: TypeAlias = tuple[np.ndarray, np.ndarray]


class MarketInputs(Protocol):
    def quote(self, date: int, end: int, price: str) -> Quote | None: ...
    def industry(self, date: int) -> pd.DataFrame | None: ...


CURRENT: ContextVar[MarketInputs | None] = ContextVar("portfolio_inputs", default=None)
