"""Lazy accessors for optional global objects (trainer, portfolio account, factor engine)."""

from __future__ import annotations

import sys
from typing import Any

from src.proj.core import SingletonMeta

__all__ = ['InstanceCollection']

def _loaded_instance(module_name: str, class_name: str, slot: str) -> Any:
    module = sys.modules.get(module_name)
    cls = vars(module).get(class_name) if module is not None else None
    return getattr(cls, slot, None)


class _Trainer:
    """Descriptor returning ``BaseTrainer._instance``."""
    def __get__(self , instance, owner):
        from src.res.model.model_module.application.trainer import ModelTrainer
        from src.res.model.runtime.trainer import BaseTrainer
        return ModelTrainer._trainer or BaseTrainer._trainer

class _Account:
    """Descriptor returning ``PortfolioAccount._account``."""
    def __get__(self , instance, owner):
        from src.res.factor.core import PortfolioAccount
        return PortfolioAccount._account
class _Factor:
    """Descriptor returning ``StockFactor._factor``."""
    def __get__(self , instance, owner):
        from src.res.factor.core import StockFactor
        return StockFactor._factor

class InstanceCollection(metaclass=SingletonMeta):
    """
    Holds optional instances used across research code.
        Proj.instances.trainer  # BaseTrainer instance
        Proj.instances.account  # PortfolioAccount instance
        Proj.instances.factor   # StockFactor instance
    """
    trainer = _Trainer()
    account = _Account()
    factor = _Factor()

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
        trainer = _loaded_instance(
            'src.res.model.model_module.application.trainer', 'ModelTrainer', '_trainer',
        ) or _loaded_instance(
            'src.res.model.runtime.trainer.base_trainer', 'BaseTrainer', '_trainer',
        )
        account = _loaded_instance(
            'src.res.factor.core.agency.portfolio_accountant', 'PortfolioAccount', '_account',
        )
        factor = _loaded_instance(
            'src.res.factor.core.classes.stock_factor', 'StockFactor', '_factor',
        )
        return {name: obj for name, obj in (
            ('trainer', trainer), ('account', account), ('factor', factor),
        ) if obj is not None}
