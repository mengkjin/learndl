"""Names of separately evaluated scores produced by each trained checkpoint."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.runtime.config import ModelConfig

__all__ = ['evaluation_score_names']


def evaluation_score_names(config: ModelConfig) -> list[str]:
    """Include the decomposed ASTGNN's stock-only score without adding a weight node."""
    names = config.submodels
    if getattr(config, 'model_module', None) == 'astgnn_base' and all(
        member.get('variant') == 'decomposed' for member in config.model_param
    ):
        return [*names, *(f'{name}_stock' for name in names)]
    return names
