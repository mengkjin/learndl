"""Read already loaded trainer, portfolio account, and factor instances."""

from __future__ import annotations

import sys
from typing import Any

from src.proj.core import SingletonMeta

__all__ = ['InstanceCollection']

def _loaded_instance(module_name: str, class_name: str, slot: str) -> Any:
    module = sys.modules.get(module_name)
    cls = vars(module).get(class_name) if module is not None else None
    return getattr(cls, slot, None)


class InstanceCollection(metaclass=SingletonMeta):
    """
    Holds optional instances used across research code.
        Proj.instances.trainer  # BaseTrainer instance
        Proj.instances.account  # PortfolioAccount instance
        Proj.instances.factor   # StockFactor instance
    """
    @property
    def trainer(self):
        return _loaded_instance(
            'src.res.model.model_module.application.trainer', 'ModelTrainer', '_trainer',
        ) or _loaded_instance(
            'src.res.model.runtime.trainer.base_trainer', 'BaseTrainer', '_trainer',
        )

    @property
    def account(self):
        current = _loaded_instance('src.res.portfolio.portfolio_accountant', 'PortfolioAccount', '_account')
        if current is not None:
            return current
        return _loaded_instance(
            'src.res.factor.core.agency.portfolio_accountant', 'PortfolioAccount', '_account',
        )

    @property
    def factor(self):
        return _loaded_instance(
            'src.res.factor.core.classes.stock_factor', 'StockFactor', '_factor',
        )

    def __repr__(self):
        active = self.status()
        return (f"InstanceCollection(trainer={active.get('trainer')} , "
                f"account={active.get('account')} , factor={active.get('factor')})")

    def info(self) -> list[str]:
        """One-line summary of which named slots are populated."""
        return [
            f'Proj States    : {list(self.status().keys())}', 
        ]

    def status(self) -> dict:
        """Map slot name to object for non-empty trainer / account / factor."""
        return {name: obj for name, obj in (
            ('trainer', self.trainer), ('account', self.account), ('factor', self.factor),
        ) if obj is not None}
