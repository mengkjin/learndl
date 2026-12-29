"""Compatibility import for src.res.portfolio.construction.annual_inputs."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.portfolio.construction import annual_inputs as _implementation

if TYPE_CHECKING:
    from src.res.portfolio.construction.annual_inputs import (
        AnnualPortfolioInputs,
        available_dates,
        rebuild,
        refresh_daily,
        verify,
        SCHEMA,
        FIRST_DATE,
        PRICES,
        COLUMNS,
        KINDS,
        Manifest,
    )

__all__ = [
    'AnnualPortfolioInputs',
    'available_dates',
    'rebuild',
    'refresh_daily',
    'verify',
    'SCHEMA',
    'FIRST_DATE',
    'PRICES',
    'COLUMNS',
    'KINDS',
    'Manifest',
]

sys.modules[__name__] = _implementation
