"""Portfolio builders configured for named factors and predictions."""
from __future__ import annotations

from src.res.portfolio.construction import builder
from src.res.portfolio.construction.builder import FMP_RESUME_VERSION
from .generator.basic import PortCreator

__all__ = ['FMP_RESUME_VERSION', 'PortfolioBuilder', 'PortfolioGroupBuilder']


class PortfolioBuilder(builder.PortfolioBuilder):
    creator_for = staticmethod(PortCreator.select_creator)


class PortfolioGroupBuilder(builder.PortfolioGroupBuilder):
    builder_type = PortfolioBuilder
