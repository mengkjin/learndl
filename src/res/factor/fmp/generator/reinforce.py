"""Supply default factor signals to the portfolio generator."""
from __future__ import annotations

from src.res.portfolio.construction.generator import reinforce
from src.res.portfolio.construction.generator.reinforce import test_type
from .basic import BasicCreatorConfig, BasicPortfolioCreator

__all__ = ['ReinforcePortfolioCreatorConfig', 'ReinforcePortfolioCreator', 'test_type']


class ReinforcePortfolioCreatorConfig(reinforce.ReinforcePortfolioCreatorConfig, BasicCreatorConfig):
    """Resolve named signals using the factor source."""


class ReinforcePortfolioCreator(reinforce.ReinforcePortfolioCreator, BasicPortfolioCreator):
    config_type = ReinforcePortfolioCreatorConfig
