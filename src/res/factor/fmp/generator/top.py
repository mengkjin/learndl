"""Supply default factor signals to the portfolio generator."""
from __future__ import annotations

from src.res.portfolio.construction.generator import top
from src.res.portfolio.construction.generator.top import test_type
from .basic import BasicCreatorConfig, BasicPortfolioCreator

__all__ = ['TopStocksPortfolioCreatorConfig', 'TopStocksPortfolioCreator', 'test_type']


class TopStocksPortfolioCreatorConfig(top.TopStocksPortfolioCreatorConfig, BasicCreatorConfig):
    """Resolve named signals using the factor source."""


class TopStocksPortfolioCreator(top.TopStocksPortfolioCreator, BasicPortfolioCreator):
    config_type = TopStocksPortfolioCreatorConfig
