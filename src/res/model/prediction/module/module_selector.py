"""
select the appropriate predictor module based on input module name or ModelConfig
"""

from __future__ import annotations
from src.res.model.config.config import ModelConfig
from src.res.model.identity.names import is_null_module_type
from src.res.model.prediction.predictor_model import PredictorModel

__all__ = ['get_predictor_module', 'build_predictor']


def build_predictor(binder, kwargs: dict) -> PredictorModel:
    """Select and bind a predictor for a configured run or a standalone prediction."""
    if isinstance(binder, ModelConfig):
        config = binder
    else:
        config = binder.config
        kwargs = binder.input_model_kwargs | kwargs
    return get_predictor_module(config, **kwargs).bound_with(binder)


def get_predictor_module(module : str | ModelConfig , *args , **kwargs) -> PredictorModel:
    if isinstance(module , str):
        module = ModelConfig(module = module)
    module_type = module.module_type
    boost_head = module.boost_head

    if module_type == 'nn' and boost_head:
        from src.res.model.prediction.module.nn_boost import NNBoost
        predictor = NNBoost(*args , **kwargs)
    elif module_type == 'nn':
        from src.res.model.prediction.module.nn import NNPredictor
        predictor = NNPredictor(*args , **kwargs)
    elif module_type == 'boost':
        from src.res.model.prediction.module.boost import BoostPredictor
        predictor = BoostPredictor(*args , **kwargs)
    elif module_type == 'linear':
        from .linear import LinearPredictor
        predictor = LinearPredictor(*args, **kwargs)
    elif is_null_module_type(module_type):
        from src.res.model.prediction.module.null import NullPredictor
        predictor = NullPredictor(*args , **kwargs)
    else:
        raise ValueError(f'invalid module type: {module_type}')
    predictor.bound_with(module)
    return predictor
