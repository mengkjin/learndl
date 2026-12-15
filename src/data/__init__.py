"""Public data access, transformation, and update interfaces."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .util import (
        INFO as INFO,
        secid_adjust as secid_adjust,
        col_reform as col_reform,
        row_filter as row_filter,
        adjust_precision as adjust_precision,
        trade_min_fillna as trade_min_fillna,
        trade_min_reform as trade_min_reform,
        trade_min_reform_pl as trade_min_reform_pl,
        chinese_to_pinyin as chinese_to_pinyin,
        DataCache as DataCache,
        DataBlock as DataBlock,
        classes as classes,
        DFCollection as DFCollection,
        PLDFCollection as PLDFCollection,
    )
    from .loader import (
        DateDataAccess as DateDataAccess,
        TRADE as TRADE,
        delisted_price_grace as delisted_price_grace,
        RISK as RISK,
        MKLINE as MKLINE,
        EXPO as EXPO,
        INDI as INDI,
        BS as BS,
        CF as CF,
        IS as IS,
        FINA as FINA,
        FinData as FinData,
        DiffMethod as DiffMethod,
        QtrMethod as QtrMethod,
        financial_observation_cache as financial_observation_cache,
        mask_unresolved_latest as mask_unresolved_latest,
        financial_change as financial_change,
        ANALYST as ANALYST,
        DataVendor as DataVendor,
        DATAVENDOR as DATAVENDOR,
        BlockLoader as BlockLoader,
        FrameLoader as FrameLoader,
        FactorLoader as FactorLoader,
        FactorCategory1Loader as FactorCategory1Loader,
    )
    from .update import (
        CustomDataUpdater as CustomDataUpdater,
        CoreDataUpdater as CoreDataUpdater,
        SellsideDataUpdater as SellsideDataUpdater,
        JSDataUpdater as JSDataUpdater,
    )
    from .preprocess import PreProcessorTask as PreProcessorTask

__getattr__, __dir__, __all__ = lazy_exports(
    globals(),
    {
        '.util': ('INFO', 'secid_adjust', 'col_reform', 'row_filter', 'adjust_precision', 'trade_min_fillna', 'trade_min_reform', 'trade_min_reform_pl', 'chinese_to_pinyin', 'DataCache', 'DataBlock', 'classes', 'DFCollection', 'PLDFCollection'),
        '.loader': ('DateDataAccess', 'TRADE', 'delisted_price_grace', 'RISK', 'MKLINE', 'EXPO', 'INDI', 'BS', 'CF', 'IS', 'FINA', 'FinData', 'DiffMethod', 'QtrMethod', 'financial_observation_cache', 'mask_unresolved_latest', 'financial_change', 'ANALYST', 'DataVendor', 'DATAVENDOR', 'BlockLoader', 'FrameLoader', 'FactorLoader', 'FactorCategory1Loader'),
        '.update': ('CustomDataUpdater', 'CoreDataUpdater', 'SellsideDataUpdater', 'JSDataUpdater'),
        '.preprocess': ('PreProcessorTask',),
    },
)
