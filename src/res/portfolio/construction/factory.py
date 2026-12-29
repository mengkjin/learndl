"""Select a portfolio creator without importing an unused solver."""
from __future__ import annotations

from collections.abc import Mapping

from .port_creator import PortCreator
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


def select_creator(
    category: str, generators: Mapping[str, type[PortCreator]] = _GENERATORS,
) -> type[PortCreator]:
    if category == 'optim':
        from src.res.portfolio.optimizer import OptimizedPortfolioCreator
        return OptimizedPortfolioCreator
    if category not in generators:
        raise ValueError(f'Unknown category: {category}')
    return generators[category]
