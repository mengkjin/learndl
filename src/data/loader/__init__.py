"""Load data access and container exports on first use."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .access import DateDataAccess as DateDataAccess
    from .trade_data import (
        TRADE as TRADE,
        delisted_price_grace as delisted_price_grace,
    )
    from .model_data import RISK as RISK
    from .min_kline import MKLINE as MKLINE
    from .exposure import EXPO as EXPO
    from .financial_data import (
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
    )
    from .analyst import ANALYST as ANALYST
    from .data_vendor import (
        DataVendor as DataVendor,
        DATAVENDOR as DATAVENDOR,
    )
    from .loader import (
        BlockLoader as BlockLoader,
        FrameLoader as FrameLoader,
        FactorLoader as FactorLoader,
        FactorCategory1Loader as FactorCategory1Loader,
    )

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    '.access': ('DateDataAccess',),
    '.trade_data': ('TRADE', 'delisted_price_grace'),
    '.model_data': ('RISK',),
    '.min_kline': ('MKLINE',),
    '.exposure': ('EXPO',),
    '.financial_data': ('INDI', 'BS', 'CF', 'IS', 'FINA', 'FinData', 'DiffMethod', 'QtrMethod', 'financial_observation_cache', 'mask_unresolved_latest', 'financial_change'),
    '.analyst': ('ANALYST',),
    '.data_vendor': ('DataVendor', 'DATAVENDOR'),
    '.loader': ('BlockLoader', 'FrameLoader', 'FactorLoader', 'FactorCategory1Loader'),
})
