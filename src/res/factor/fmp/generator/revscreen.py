"""Supply default factor signals to the portfolio generator."""
from __future__ import annotations

from src.res.portfolio.construction.generator import revscreen
from src.res.portfolio.construction.generator.revscreen import test_type
from .basic import BasicCreatorConfig, BasicPortfolioCreator

__all__ = ['RevScreeningPortfolioCreatorConfig', 'RevScreeningPortfolioCreator', 'test_type']


class RevScreeningPortfolioCreatorConfig(revscreen.RevScreeningPortfolioCreatorConfig, BasicCreatorConfig):
    """Resolve named signals using the factor source."""


class RevScreeningPortfolioCreator(revscreen.RevScreeningPortfolioCreator, BasicPortfolioCreator):
    config_type = RevScreeningPortfolioCreatorConfig
