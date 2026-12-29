"""Compatibility alias for src.ops.maintenance_jobs.repair_microcap, sharing the original module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.ops.maintenance_jobs import repair_microcap as _implementation

if TYPE_CHECKING:
    from src.ops.maintenance_jobs.repair_microcap import (
        check_prices as check_prices,
        checked_return as checked_return,
        diagnose_missing_returns as diagnose_missing_returns,
        market_cache_paths as market_cache_paths,
        rebuild_microcap as rebuild_microcap,
        repair_all as repair_all,
        repair_price_inputs as repair_price_inputs,
        save_block as save_block,
    )

__all__ = [
    'check_prices', 'checked_return', 'diagnose_missing_returns', 'market_cache_paths',
    'rebuild_microcap', 'repair_all', 'repair_price_inputs', 'save_block',
]

sys.modules[__name__] = _implementation
