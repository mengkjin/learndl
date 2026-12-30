"""Select a portfolio creator without importing an unused solver."""
from __future__ import annotations

from src.res.portfolio.port_creator import PortCreator
from .generator import (
    TopStocksPortfolioCreator, ScreeningPortfolioCreator, RevScreeningPortfolioCreator,
    ReinforcePortfolioCreator,
)

__all__ = ['select_creator']


_GENERATORS: dict[str, type[PortCreator]] = {
    'top': TopStocksPortfolioCreator,
    'screen': ScreeningPortfolioCreator,
    'revscreen': RevScreeningPortfolioCreator,
    'reinforce': ReinforcePortfolioCreator,
}


def select_creator(category: str) -> type[PortCreator]:
    if category == 'optim':
        from src.res.portfolio.optimizer import OptimizedPortfolioCreator
        return OptimizedPortfolioCreator
    if category not in _GENERATORS:
        raise ValueError(f'Unknown category: {category}')
    return _GENERATORS[category]
