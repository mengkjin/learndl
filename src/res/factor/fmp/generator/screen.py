"""Supply default factor signals to the portfolio generator."""
from __future__ import annotations

from src.res.portfolio.construction.generator import screen
from src.res.portfolio.construction.generator.screen import test_type
from .basic import BasicCreatorConfig, BasicPortfolioCreator

__all__ = ['ScreeningPortfolioCreatorConfig', 'ScreeningPortfolioCreator', 'test_type']


class ScreeningPortfolioCreatorConfig(screen.ScreeningPortfolioCreatorConfig, BasicCreatorConfig):
    """Resolve named signals using the factor source."""


class ScreeningPortfolioCreator(screen.ScreeningPortfolioCreator, BasicPortfolioCreator):
    config_type = ScreeningPortfolioCreatorConfig
