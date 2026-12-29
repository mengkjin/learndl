"""Bind the factor signal source at the FMP entry point."""
from __future__ import annotations

from typing import ClassVar

from src.data.util.prices.adjusted import rebalance_candidates
from src.res.portfolio.construction import port_creator, select_creator
from src.res.portfolio.construction.generator import basic
from src.res.portfolio.construction.generator.basic import _DefaultValue as _DefaultValue

__all__ = ['BasicCreatorConfig', 'BasicPortfolioCreator', 'PortCreator']


class BasicCreatorConfig(basic.BasicCreatorConfig):
    @staticmethod
    def default_source(value):
        from src.res.factor.core.classes.alpha_model import AlphaComponent
        return AlphaComponent(value)

    @staticmethod
    def rebalance_candidates(universe, model_date):
        return rebalance_candidates(universe, model_date)


class PortCreator(port_creator.PortCreator):
    generators: ClassVar[dict[str, type[port_creator.PortCreator]]]

    @classmethod
    def select_creator(cls, category: str) -> type[port_creator.PortCreator]:
        creator = select_creator(category, cls.generators)
        if category == 'optim':
            PortCreator.register(creator)
        return creator


class BasicPortfolioCreator(basic.BasicPortfolioCreator, PortCreator):
    """Base for the historical factor-aware generators."""
