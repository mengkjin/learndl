"""Compatibility alias for src.res.derived.week_rank_loser, sharing the original module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.derived import week_rank_loser as _implementation

if TYPE_CHECKING:
    from src.res.derived.week_rank_loser import (
        WeekRankLoserUpdater as WeekRankLoserUpdater,
        calc_week_rank_loser as calc_week_rank_loser,
    )

__all__ = ['WeekRankLoserUpdater', 'calc_week_rank_loser']

sys.modules[__name__] = _implementation
