"""Factor generator selection and compatibility exports."""
from __future__ import annotations

from .basic import PortCreator
from .top import TopStocksPortfolioCreator
from .screen import ScreeningPortfolioCreator
from .revscreen import RevScreeningPortfolioCreator
from .reinforce import ReinforcePortfolioCreator

__all__ = [
    'PortCreator', 'TopStocksPortfolioCreator', 'ScreeningPortfolioCreator',
    'RevScreeningPortfolioCreator', 'ReinforcePortfolioCreator',
]


PortCreator.generators = {
    'top': TopStocksPortfolioCreator,
    'screen': ScreeningPortfolioCreator,
    'revscreen': RevScreeningPortfolioCreator,
    'reinforce': ReinforcePortfolioCreator,
}
