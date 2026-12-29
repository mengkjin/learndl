"""Compatibility alias for src.res.derived.labels, sharing the original module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.derived import labels as _implementation

if TYPE_CHECKING:
    from src.res.derived.labels import (
        ClassicLabelsUpdater as ClassicLabelsUpdater,
        calc_classic_labels as calc_classic_labels,
        calc_price_labels as calc_price_labels,
        get_period_ret as get_period_ret,
    )

__all__ = ['ClassicLabelsUpdater', 'calc_classic_labels', 'calc_price_labels', 'get_period_ret']

sys.modules[__name__] = _implementation
