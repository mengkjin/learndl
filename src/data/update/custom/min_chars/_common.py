"""Compatibility alias for src.data.transform.min_chars._common, sharing the original module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.data.transform.min_chars import _common as _implementation

if TYPE_CHECKING:
    from src.data.transform.min_chars._common import (
        DB_MIN_SRC as DB_MIN_SRC,
        DB_SRC as DB_SRC,
        INCR_LOOKBACK_TD as INCR_LOOKBACK_TD,
        INT_COLS as INT_COLS,
        MAX_MINUTE as MAX_MINUTE,
        MIN_KEY as MIN_KEY,
        MinCharsSchedule as MinCharsSchedule,
        N_SESS as N_SESS,
        RET_PANEL_COLS as RET_PANEL_COLS,
        START_DATE as START_DATE,
        follow_source_dates as follow_source_dates,
        load_daily_chars as load_daily_chars,
        load_ret_panel as load_ret_panel,
        min_dates as min_dates,
        prepare_ret_bars as prepare_ret_bars,
        ret_path_expr as ret_path_expr,
        safe_div as safe_div,
        save_stage_df as save_stage_df,
        to_date_secid as to_date_secid,
        trailing_aligned_dates as trailing_aligned_dates,
        trailing_min_dates as trailing_min_dates,
    )

__all__ = [
    'DB_MIN_SRC', 'DB_SRC', 'INCR_LOOKBACK_TD', 'INT_COLS', 'MAX_MINUTE', 'MIN_KEY', 'MinCharsSchedule',
    'N_SESS', 'RET_PANEL_COLS', 'START_DATE', 'follow_source_dates', 'load_daily_chars',
    'load_ret_panel', 'min_dates', 'prepare_ret_bars', 'ret_path_expr', 'safe_div', 'save_stage_df',
    'to_date_secid', 'trailing_aligned_dates', 'trailing_min_dates',
]

sys.modules[__name__] = _implementation
