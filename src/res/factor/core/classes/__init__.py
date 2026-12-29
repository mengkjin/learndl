"""Retain historical factor imports without starting portfolio construction or analysis."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from . import port as port
    from .port import (
        Port as Port,
    )
    from . import alpha_model as alpha_model
    from .alpha_model import (
        AlphaModel as AlphaModel,
        Amodel as Amodel,
        AlphaComposite as AlphaComposite,
        AlphaScreener as AlphaScreener,
    )
    from . import risk_model as risk_model
    from .risk_model import (
        RiskModel as RiskModel,
        Rmodel as Rmodel,
        RiskAnalytic as RiskAnalytic,
        RiskProfile as RiskProfile,
        Attribution as Attribution,
        RISK_MODEL as RISK_MODEL,
    )
    from . import portfolio as portfolio
    from .portfolio import (
        Portfolio as Portfolio,
    )
    from . import benchmark as benchmark
    from .benchmark import (
        Benchmark as Benchmark,
    )
    from . import stock_factor as stock_factor
    from .stock_factor import (
        StockFactor as StockFactor,
    )
    from . import universe as universe
    from .universe import (
        Universe as Universe,
    )

__getattr__, __dir__, __all__ = lazy_exports(
    globals(),
    {
        '.port': ('Port',),
        '.alpha_model': ('AlphaModel', 'Amodel', 'AlphaComposite', 'AlphaScreener'),
        '.risk_model': ('RiskModel', 'Rmodel', 'RiskAnalytic', 'RiskProfile', 'Attribution', 'RISK_MODEL'),
        '.portfolio': ('Portfolio',),
        '.benchmark': ('Benchmark',),
        '.stock_factor': ('StockFactor',),
        '.universe': ('Universe',),
    },
    modules={
        'port': '.port',
        'alpha_model': '.alpha_model',
        'risk_model': '.risk_model',
        'portfolio': '.portfolio',
        'benchmark': '.benchmark',
        'stock_factor': '.stock_factor',
        'universe': '.universe',
    },
)
