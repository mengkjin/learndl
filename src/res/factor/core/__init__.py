"""Retain historical factor imports without starting portfolio construction or analysis."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from . import classes as classes
    from .classes import (
        port as port,
        alpha_model as alpha_model,
        risk_model as risk_model,
        portfolio as portfolio,
        benchmark as benchmark,
        stock_factor as stock_factor,
        universe as universe,
        Port as Port,
        AlphaModel as AlphaModel,
        Amodel as Amodel,
        AlphaComposite as AlphaComposite,
        AlphaScreener as AlphaScreener,
        RiskModel as RiskModel,
        Rmodel as Rmodel,
        RiskAnalytic as RiskAnalytic,
        RiskProfile as RiskProfile,
        Attribution as Attribution,
        RISK_MODEL as RISK_MODEL,
        Portfolio as Portfolio,
        Benchmark as Benchmark,
        StockFactor as StockFactor,
        Universe as Universe,
    )
    from . import agency as agency
    from .agency import (
        port_creator as port_creator,
        portfolio_accountant as portfolio_accountant,
        portfolio_conditioner as portfolio_conditioner,
        PortCreateAccuracy as PortCreateAccuracy,
        PortCreateUtility as PortCreateUtility,
        PortCreator as PortCreator,
        PortCreateResult as PortCreateResult,
        PortfolioAccountManager as PortfolioAccountManager,
        PortfolioAccountant as PortfolioAccountant,
        PortfolioAccount as PortfolioAccount,
        BaseConditioner as BaseConditioner,
    )
    from . import stats as stats

__getattr__, __dir__, __all__ = lazy_exports(
    globals(),
    {
        '.classes': (
            'port', 'alpha_model', 'risk_model', 'portfolio', 'benchmark',
            'stock_factor', 'universe', 'Port', 'AlphaModel', 'Amodel',
            'AlphaComposite', 'AlphaScreener', 'RiskModel', 'Rmodel', 'RiskAnalytic',
            'RiskProfile', 'Attribution', 'RISK_MODEL', 'Portfolio', 'Benchmark',
            'StockFactor', 'Universe',
        ),
        '.agency': (
            'port_creator', 'portfolio_accountant', 'portfolio_conditioner', 'PortCreateAccuracy', 'PortCreateUtility',
            'PortCreator', 'PortCreateResult', 'PortfolioAccountManager', 'PortfolioAccountant', 'PortfolioAccount',
            'BaseConditioner',
        ),
    },
    modules={
        'classes': '.classes',
        'agency': '.agency',
        'stats': '.stats',
    },
)
