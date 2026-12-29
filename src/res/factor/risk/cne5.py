"""Compatibility alias for src.res.risk.cne5, sharing the original module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.res.risk import cne5 as _implementation

if TYPE_CHECKING:
    from src.res.risk.cne5 import (
        CALENDAR as CALENDAR,
        DATAVENDOR as DATAVENDOR,
        DateDfs as DateDfs,
        DateSeriesDict as DateSeriesDict,
        ModelJobType as ModelJobType,
        TuShareCNE5_Calculator as TuShareCNE5_Calculator,
        parse_cov_output as parse_cov_output,
        parse_sd_output as parse_sd_output,
        parse_ts_input as parse_ts_input,
    )

__all__ = [
    'CALENDAR', 'DATAVENDOR', 'DateDfs', 'DateSeriesDict', 'ModelJobType', 'TuShareCNE5_Calculator',
    'parse_cov_output', 'parse_sd_output', 'parse_ts_input',
]

sys.modules[__name__] = _implementation
