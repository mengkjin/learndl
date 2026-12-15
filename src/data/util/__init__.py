"""Data transformation and price utilities."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .stock_info import INFO as INFO
    from .transform import (
        secid_adjust as secid_adjust,
        col_reform as col_reform,
        row_filter as row_filter,
        adjust_precision as adjust_precision,
        trade_min_fillna as trade_min_fillna,
        trade_min_reform as trade_min_reform,
        trade_min_reform_pl as trade_min_reform_pl,
        chinese_to_pinyin as chinese_to_pinyin,
    )
    from src.data.containers import (
        DataCache as DataCache,
        DataBlock as DataBlock,
    )
    from . import classes as classes
    from .df_collection import (
        DFCollection as DFCollection,
        PLDFCollection as PLDFCollection,
    )

__getattr__, __dir__, __all__ = lazy_exports(
    globals(),
    {
        '.stock_info': ('INFO',),
        '.transform': ('secid_adjust', 'col_reform', 'row_filter', 'adjust_precision', 'trade_min_fillna', 'trade_min_reform', 'trade_min_reform_pl', 'chinese_to_pinyin'),
        'src.data.containers': ('DataCache', 'DataBlock'),
        '.df_collection': ('DFCollection', 'PLDFCollection'),
    },
    modules={'classes': '.classes'},
)
